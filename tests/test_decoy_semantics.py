"""A decoy changes what is announced, never what is rewarded.

The single-goal and multi-item environments both keep an announced objective
(what the agent, its options and the detectors read) separate from a rewarded
one. These tests pin the invariant that a decoy moves only the first.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import pytest

from hrl_termination.agents.shaping import ActionDistanceOracle
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv
from hrl_termination.envs.goal_change_generator import (
    ChangeFrequency,
    ChangeSeverity,
    TriggerMode,
)
from hrl_termination.envs.multi_item_env import MultiItemEnv


PICKUP = 3
WAIT = 6


def _single_goal_env(seed: int, change_step: int = 4, duration: int = 40) -> DynamicGoalEnv:
    return DynamicGoalEnv(
        grid_size=9,
        num_keys=4,
        layout="four_rooms",
        max_steps=200,
        goal_change_config=dict(
            mode=TriggerMode.FIXED_STEP,
            severity=ChangeSeverity.DECOY,
            frequency=ChangeFrequency.SINGLE,
            fixed_change_step=change_step,
            decoy_duration=duration,
        ),
        seed=seed,
    )


def _multi_env(
    seed: int,
    severity: str = "decoy",
    change_step: int = 4,
    duration: int = 60,
    selection_reference: str = "initial_agent",
) -> MultiItemEnv:
    return MultiItemEnv(
        grid_size=13,
        num_keys=6,
        order_length=3,
        layout="four_rooms",
        max_steps=250,
        goal_change_config=dict(
            change_step_mode="fixed",
            fixed_change_step=change_step,
            severity=severity,
            decoy_duration=duration,
            selection_reference=selection_reference,
        ),
        seed=seed,
    )


class Pickup(NamedTuple):
    """Outcome of driving the environment onto one key."""
    done: bool
    reward: float
    terminated: bool
    info: Optional[dict]


def _walk_to_key(env, color: str, budget: int = 200) -> Pickup:
    """Drive the env to pick up ``color`` and report that step's outcome."""
    oracle = ActionDistanceOracle(color)
    info: Optional[dict] = None
    reward = 0.0
    for _ in range(budget):
        state = env.get_grid_state()
        actions = oracle.optimal_actions(state)
        if not actions:
            return Pickup(False, reward, False, info)
        _, reward, terminated, truncated, info = env.step(actions[0])
        if actions[0] == PICKUP:
            return Pickup(True, reward, terminated, info)
        if terminated or truncated:
            return Pickup(False, reward, terminated, info)
    return Pickup(False, reward, False, info)


def _advance_into_decoy(env) -> None:
    """Step with no-ops until the decoy announcement has fired."""
    for _ in range(60):
        env.step(WAIT)
        if env.current_goal != env.true_goal:
            return
    raise AssertionError("decoy never fired")


# ---------------------------------------------------------------------------
# Single goal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 8, 13])
def test_announced_decoy_key_is_not_rewarded_and_does_not_terminate(seed: int) -> None:
    env = _single_goal_env(seed)
    try:
        env.reset(seed=seed)
        _advance_into_decoy(env)
        decoy_goal = env.current_goal
        true_goal = env.true_goal
        assert decoy_goal != true_goal

        outcome = _walk_to_key(env, decoy_goal)
        if not outcome.done:
            pytest.skip("decoy key unreachable on this seed")
        assert env.carrying is not None and env.carrying.color == decoy_goal
        # Carrying the announced decoy is exactly a wrong key: penalised, live.
        assert not outcome.terminated
        assert outcome.reward == pytest.approx(-0.1)
        assert env.true_goal == true_goal
    finally:
        env.close()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 8, 13])
def test_true_key_is_rewarded_during_the_decoy_window(seed: int) -> None:
    env = _single_goal_env(seed)
    try:
        env.reset(seed=seed)
        _advance_into_decoy(env)
        true_goal = env.true_goal
        assert env.current_goal != true_goal

        oracle = ActionDistanceOracle(true_goal)
        terminated = False
        reward = 0.0
        for _ in range(200):
            actions = oracle.optimal_actions(env.get_grid_state())
            assert actions, "true key must stay reachable"
            _, reward, terminated, truncated, _ = env.step(actions[0])
            if terminated or truncated:
                break
        # The announcement is still the decoy, yet the true key pays out.
        assert env.current_goal != true_goal
        assert terminated
        assert reward == pytest.approx(1.0)
    finally:
        env.close()


def test_decoy_step_reward_is_the_ordinary_wrong_key_penalty() -> None:
    env = _single_goal_env(seed=1)
    try:
        env.reset(seed=1)
        _advance_into_decoy(env)
        decoy_goal = env.current_goal
        oracle = ActionDistanceOracle(decoy_goal)
        reward, terminated = 0.0, False
        for _ in range(200):
            actions = oracle.optimal_actions(env.get_grid_state())
            if not actions:
                pytest.skip("decoy key unreachable on this seed")
            action = actions[0]
            _, reward, terminated, truncated, _ = env.step(action)
            if action == PICKUP or terminated or truncated:
                break
        assert not terminated
        assert reward == pytest.approx(-0.1)
    finally:
        env.close()


@pytest.mark.parametrize("seed", [0, 1, 2, 4, 7])
def test_announced_equals_true_after_the_revert(seed: int) -> None:
    env = _single_goal_env(seed, change_step=4, duration=6)
    try:
        env.reset(seed=seed)
        _advance_into_decoy(env)
        assert env.current_goal != env.true_goal
        for _ in range(20):
            env.step(WAIT)
            if env.current_goal == env.true_goal:
                break
        assert env.current_goal == env.true_goal
        state = env.get_grid_state()
        assert state["announced_goal"] == state["current_goal"] == state["true_goal"]
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Multi item
# ---------------------------------------------------------------------------


def _multi_into_decoy(env: MultiItemEnv) -> str:
    """No-op until the decoy fires; returns the announced-only item."""
    for _ in range(80):
        env.step(WAIT)
        announced_only = [
            c for c in env.unfulfilled_order if c not in env.true_unfulfilled_order
        ]
        if announced_only:
            return announced_only[0]
    raise AssertionError("multi-item decoy never fired")


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 8, 13, 21])
def test_collecting_the_announced_decoy_item_is_rejected(seed: int) -> None:
    env = _multi_env(seed)
    try:
        env.reset(seed=seed)
        decoy_item = _multi_into_decoy(env)
        outcome = _walk_to_key(env, decoy_item)
        if not outcome.done:
            pytest.skip("decoy item unreachable on this seed")
        info = outcome.info
        assert info is not None
        assert info["wrong_pickup"] == decoy_item
        assert not outcome.terminated
        assert outcome.reward < 0.0
        assert decoy_item not in info["collected_items"]
        # The key is put back on the floor, not consumed.
        assert decoy_item in env.key_positions
        assert env.carrying is None
    finally:
        env.close()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 8, 13, 21])
def test_collecting_a_true_item_during_the_decoy_window_is_accepted(seed: int) -> None:
    env = _multi_env(seed)
    try:
        env.reset(seed=seed)
        _multi_into_decoy(env)
        target = env.true_unfulfilled_order[0]
        outcome = _walk_to_key(env, target)
        if not outcome.done:
            pytest.skip("true item unreachable on this seed")
        info = outcome.info
        assert info is not None
        assert info["wrong_pickup"] is None
        assert outcome.reward > 0.0
        assert target in info["collected_items"]
        assert target not in info["true_unfulfilled_order"]
    finally:
        env.close()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 8, 13, 21])
def test_termination_requires_the_true_order_and_excludes_decoys(seed: int) -> None:
    env = _multi_env(seed)
    try:
        env.reset(seed=seed)
        decoy_item: Optional[str] = None
        terminated = False
        info: Optional[dict] = None
        for _ in range(60):
            announced_only = [
                c for c in env.unfulfilled_order if c not in env.true_unfulfilled_order
            ]
            if announced_only:
                decoy_item = announced_only[0]
            targets = list(env.true_unfulfilled_order)
            if not targets:
                break
            best_actions, best_distance = None, None
            for color in targets:
                oracle = ActionDistanceOracle(color)
                distance = oracle.distance(env.get_grid_state())
                if distance is None:
                    continue
                if best_distance is None or distance < best_distance:
                    best_actions = oracle.optimal_actions(env.get_grid_state())
                    best_distance = distance
            if not best_actions:
                break
            _, _, terminated, truncated, info = env.step(best_actions[0])
            assert decoy_item is None or decoy_item not in env.collected_items
            if terminated or truncated:
                break

        assert terminated, "the true order should be completable"
        assert info is not None
        assert info["true_unfulfilled_order"] == []
        assert sorted(info["collected_items"]) == sorted(info["true_target_order"])
        if decoy_item is not None:
            assert decoy_item not in info["collected_items"]
    finally:
        env.close()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5])
def test_announced_order_matches_true_order_after_the_revert(seed: int) -> None:
    env = _multi_env(seed, duration=8)
    try:
        env.reset(seed=seed)
        _multi_into_decoy(env)
        for _ in range(30):
            env.step(WAIT)
            if env.unfulfilled_order == env.true_unfulfilled_order:
                break
        assert env.target_order == env.true_target_order
        assert env.unfulfilled_order == env.true_unfulfilled_order
    finally:
        env.close()


@pytest.mark.parametrize("severity", ["conflicting", "compatible"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 8])
def test_non_decoy_changes_move_both_orders(severity: str, seed: int) -> None:
    env = _multi_env(seed, severity=severity)
    try:
        env.reset(seed=seed)
        for _ in range(60):
            _, _, _, _, info = env.step(WAIT)
            if info["order_change_event"] is not None:
                break
        if env.order_change_event is None:
            pytest.skip(f"no valid {severity} change on this seed")
        assert env.target_order == env.true_target_order
        assert env.unfulfilled_order == env.true_unfulfilled_order
    finally:
        env.close()
