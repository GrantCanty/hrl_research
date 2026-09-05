"""Tests for the exact multi-item collection planner.

The planner claims to be optimal, so the tests pin it against the two things
that make that claim falsifiable: the single-target action oracle it must agree
with on a one-item set, and the greedy nearest-item chaining it replaces, which
it must never lose to and does sometimes beat.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pytest

from hrl_termination.agents.shaping import ActionDistanceOracle
from hrl_termination.envs.multi_item_env import MultiItemEnv
from hrl_termination.mismatch.multi_item import DIRECTION_VECTORS
from hrl_termination.oracle.multi_item_oracle import (
    PICKUP,
    exact_collection_distance,
    plan_collect_all,
)

GRID_SIZE = 13
LAYOUT = "four_rooms"
MAX_STEPS = 400


# ---------------------------------------------------------------------------
# Greedy reference controller (what the benchmark used to call "BFS optimal")
# ---------------------------------------------------------------------------

def greedy_action(
    state: dict,
    remaining: Set[str],
    oracles: Dict[str, ActionDistanceOracle],
) -> Optional[int]:
    """Next action of the nearest-outstanding-item controller."""
    best, best_distance = None, None
    for color in sorted(remaining):
        oracle = oracles.setdefault(color, ActionDistanceOracle(color))
        d = oracle.distance(state)
        if d is None:
            continue
        if best_distance is None or d < best_distance:
            best, best_distance = color, d
    if best is None:
        return None
    actions = oracles[best].optimal_actions(state)
    return actions[0] if actions else PICKUP


# ---------------------------------------------------------------------------
# Standalone layout + transition model, so a counterexample can be hand-built
# ---------------------------------------------------------------------------

def open_room(width: int, height: int) -> np.ndarray:
    walkable = np.ones((width, height), dtype=bool)
    walkable[0, :] = walkable[width - 1, :] = False
    walkable[:, 0] = walkable[:, height - 1] = False
    return walkable


def make_state(
    walkable: np.ndarray,
    pos: Tuple[int, int],
    direction: int,
    keys: Dict[str, Tuple[int, int]],
) -> dict:
    return {
        "walkable": walkable,
        "agent_pos": pos,
        "agent_dir": direction,
        "key_cells": dict(keys),
        "key_positions": dict(keys),
        "carrying": None,
        "width": walkable.shape[0],
        "height": walkable.shape[1],
    }


def apply(state: dict, action: int, targets: Set[str]) -> dict:
    """MultiItemEnv's transition restricted to the planner's four actions."""
    x, y = state["agent_pos"]
    direction = state["agent_dir"]
    walkable = state["walkable"]
    keys = dict(state["key_cells"])

    if action == 0:
        direction = (direction - 1) % 4
    elif action == 1:
        direction = (direction + 1) % 4
    elif action == 2:
        dx, dy = DIRECTION_VECTORS[direction]
        nx, ny = x + dx, y + dy
        if walkable[nx, ny] and (nx, ny) not in set(keys.values()):
            x, y = nx, ny
    elif action == PICKUP:
        dx, dy = DIRECTION_VECTORS[direction]
        front = (x + dx, y + dy)
        for color, pos in list(keys.items()):
            if pos == front and color in targets:
                del keys[color]
    return make_state(walkable, (x, y), direction, keys)


def run_controller(state: dict, targets: List[str], greedy: bool, limit: int = 500) -> Optional[int]:
    """Actions the controller spends collecting ``targets``, or ``None``."""
    remaining = set(targets)
    oracles: Dict[str, ActionDistanceOracle] = {}
    steps = 0
    while remaining and steps < limit:
        if greedy:
            action = greedy_action(state, remaining, oracles)
        else:
            _total, action = plan_collect_all(state, sorted(remaining))
        if action is None:
            return None
        state = apply(state, action, remaining)
        remaining = {c for c in remaining if c in state["key_cells"]}
        steps += 1
    return steps if not remaining else None


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def make_env(seed: int) -> MultiItemEnv:
    """A multi-item episode with no order change, so the objective is fixed."""
    return MultiItemEnv(
        grid_size=GRID_SIZE,
        layout=LAYOUT,
        num_keys=4,
        order_length=3,
        max_steps=MAX_STEPS,
        goal_change_config=None,
        seed=seed,
    )


def run_env_controller(env: MultiItemEnv, greedy: bool) -> Optional[int]:
    """Drive a live ``MultiItemEnv`` with one of the two controllers."""
    env.reset()
    state = env.get_grid_state()
    oracles: Dict[str, ActionDistanceOracle] = {}
    steps = 0
    done = False
    while not done and steps < MAX_STEPS:
        remaining = set(env.unfulfilled_order)
        if not remaining:
            break
        if greedy:
            action = greedy_action(state, remaining, oracles)
        else:
            _total, action = plan_collect_all(state, sorted(remaining))
        if action is None:
            return None
        _obs, _reward, terminated, truncated, _info = env.step(action)
        steps += 1
        state = env.get_grid_state()
        done = terminated or truncated
    return steps if not env.unfulfilled_order else None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_greedy_is_suboptimal_on_a_hand_built_layout():
    """Three items on a line where nearest-first forces a long backtrack.

    The agent stands at x=8; the items sit at x=10 (+2), x=4 (-4) and x=20
    (+12) on the row above the corridor, so none of them blocks the route.
    Nearest-first takes x=10 and then has to cross the whole corridor twice;
    starting with the far-side item at x=4 and sweeping right does not.
    """
    walkable = open_room(24, 7)
    keys = {"red": (10, 2), "blue": (4, 2), "green": (20, 2)}
    state = make_state(walkable, (8, 3), 0, keys)
    targets = sorted(keys)

    singles = {c: ActionDistanceOracle(c).distance(state) for c in targets}
    assert singles["red"] < singles["blue"] < singles["green"], singles

    exact = exact_collection_distance(state, targets)
    greedy = run_controller(state, targets, greedy=True)
    executed = run_controller(state, targets, greedy=False)

    assert executed == exact
    assert greedy is not None
    assert exact < greedy, f"exact={exact} greedy={greedy}"


@pytest.mark.parametrize("seed", range(12))
def test_single_item_matches_the_action_distance_oracle(seed):
    """With one target the set planner must reduce to the single-goal oracle."""
    env = make_env(seed)
    env.reset()

    # Several poses per layout: the reset pose, then poses reached by walking
    # the exact plan for the whole order, so the states are ones a controller
    # actually visits rather than only the initial one.
    checked = 0
    state = env.get_grid_state()
    for _ in range(12):
        for color in env.unfulfilled_order:
            expected = ActionDistanceOracle(color).distance(state)
            actual = exact_collection_distance(state, [color])
            if expected is None:
                continue
            assert actual == expected, (seed, color, actual, expected)
            checked += 1
        _total, action = plan_collect_all(state, list(env.unfulfilled_order))
        if action is None:
            break
        _obs, _r, terminated, truncated, _info = env.step(action)
        state = env.get_grid_state()
        if terminated or truncated or not env.unfulfilled_order:
            break
    assert checked > 0


def test_exact_never_loses_to_greedy_over_random_seeds(capsys):
    """Exact <= greedy on 50 seeds, with how often it is strictly better."""
    strictly_better = 0
    compared = 0
    total_exact = 0
    total_greedy = 0
    for seed in range(1000, 1050):
        exact = run_env_controller(make_env(seed), greedy=False)
        greedy = run_env_controller(make_env(seed), greedy=True)
        if exact is None or greedy is None:
            continue
        compared += 1
        total_exact += exact
        total_greedy += greedy
        assert exact <= greedy, f"seed={seed} exact={exact} greedy={greedy}"
        strictly_better += int(exact < greedy)

    assert compared >= 45, f"only {compared}/50 seeds were comparable"
    with capsys.disabled():
        print(
            f"\n  exact < greedy on {strictly_better}/{compared} seeds; "
            f"mean steps exact={total_exact / compared:.2f} "
            f"greedy={total_greedy / compared:.2f}"
        )


@pytest.mark.parametrize("seed", range(2000, 2020))
def test_plan_is_executable_in_the_environment(seed):
    """Re-planning every step collects the order in exactly the planned count."""
    env = make_env(seed)
    env.reset()
    state = env.get_grid_state()
    planned = exact_collection_distance(state, list(env.unfulfilled_order))

    executed = run_env_controller(make_env(seed), greedy=False)
    assert executed == planned, (seed, executed, planned)
    assert planned < MAX_STEPS
