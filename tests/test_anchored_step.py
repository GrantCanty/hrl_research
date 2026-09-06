"""Anchored timing must expose every controller to the same change.

A global fixed step is matched but not exposing: under matched planning the
replaced item is the one nearest the start, so a controller that heads straight
for it collects it well before a step like 25 arrives and the intervention is
skipped, quietly turning the episode into a no-change episode for that
controller only. Anchoring the step to ``d0`` — the primitive-action distance
from the reset pose to that very item — removes the race: no controller can
collect the item in fewer than ``d0`` actions, so any fraction below one fires
while the item is still on the floor, on the same step, for everyone.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import pytest

from hrl_termination.agents.shaping import ActionDistanceOracle
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv
from hrl_termination.envs.goal_change_generator import (
    ChangeFrequency,
    ChangeSeverity,
    TriggerMode,
)
from hrl_termination.envs.multi_item_env import MultiItemEnv


SEEDS = list(range(50))
MAX_STEPS = 150
WAIT = 6
ANCHOR_WINDOW = (0.25, 0.75)


def _make_env(
    seed: int,
    severity: str = "conflicting",
    mode: str = "anchored",
    anchor_fraction: float = 0.5,
) -> MultiItemEnv:
    return MultiItemEnv(
        grid_size=13,
        num_keys=6,
        order_length=2,
        layout="four_rooms",
        max_steps=MAX_STEPS,
        goal_change_config=dict(
            change_step_mode=mode,
            anchor_fraction=anchor_fraction,
            anchor_window=ANCHOR_WINDOW,
            severity=severity,
            decoy_duration=15,
            selection_reference="initial_agent",
        ),
        seed=seed,
    )


def _window_bounds(d0: int) -> tuple:
    """The step range an anchored_random draw is allowed to fall in."""
    def clamp(step: int) -> int:
        return max(1, min(step, d0 - 1)) if d0 > 1 else 1

    low = clamp(max(1, math.ceil(ANCHOR_WINDOW[0] * d0)))
    high = clamp(max(low, math.ceil(ANCHOR_WINDOW[1] * d0)))
    return low, max(low, high)


def _nearest_outstanding(env: MultiItemEnv) -> Optional[str]:
    """Controller A: always head for the nearest announced outstanding item."""
    state = env.get_grid_state()
    best, best_distance = None, None
    for color in env.unfulfilled_order:
        distance = ActionDistanceOracle(color).distance(state)
        if distance is None:
            continue
        if best_distance is None or distance < best_distance:
            best, best_distance = color, distance
    return best


def _last_in_order(env: MultiItemEnv) -> Optional[str]:
    """Controller B: work the announced order back to front."""
    for color in reversed(env.unfulfilled_order):
        if ActionDistanceOracle(color).distance(env.get_grid_state()) is not None:
            return color
    return None


def _run(env: MultiItemEnv, seed: int, pick_target) -> Dict[str, object]:
    """Roll one scripted controller out and report what it saw."""
    _, info = env.reset(seed=seed)
    result: Dict[str, object] = {
        "scheduled": info["scheduled_change_step"],
        "anchor_distance": info["anchor_distance"],
        "anchor_fallback": info["anchor_fallback"],
        "planned": (info["planned_replaced_item"], info["planned_replacement"]),
        "fired": None,
        "skip_reason": None,
    }
    for _ in range(MAX_STEPS):
        target = pick_target(env)
        if target is None:
            action = WAIT
        else:
            actions = ActionDistanceOracle(target).optimal_actions(env.get_grid_state())
            action = actions[0] if actions else WAIT
        _, _, terminated, truncated, info = env.step(action)
        event = info.get("order_change_event")
        if event is not None and result["fired"] is None:
            result["fired"] = (event.step, event.old_goal, event.new_goal)
        if info.get("goal_change_skipped") and result["skip_reason"] is None:
            result["skip_reason"] = info["goal_change_skipped"]
        if terminated or truncated:
            break
    env.close()
    return result


@pytest.mark.parametrize("severity", ["conflicting", "decoy"])
def test_anchored_change_fires_identically_for_both_controllers(
    severity: str, capsys
) -> None:
    fired_a = fired_b = 0
    skipped: Dict[str, int] = {}
    for seed in SEEDS:
        a = _run(_make_env(seed, severity), seed, _nearest_outstanding)
        b = _run(_make_env(seed, severity), seed, _last_in_order)

        assert a["scheduled"] == b["scheduled"], f"seed {seed}: schedule differs"
        assert a["planned"] == b["planned"], f"seed {seed}: plan differs"
        assert (a["fired"] is None) == (b["fired"] is None), (
            f"seed {seed}: one controller got the change and the other did not "
            f"({a['fired']} vs {b['fired']})"
        )
        if a["fired"] is not None:
            fired_a += 1
            fired_b += 1
            assert a["fired"] == b["fired"], (
                f"seed {seed}: {a['fired']} vs {b['fired']}"
            )
            assert a["fired"][0] == a["scheduled"]
        else:
            reason = a["skip_reason"]
            assert reason == b["skip_reason"]
            skipped[reason or "not_triggered"] = skipped.get(
                reason or "not_triggered", 0
            ) + 1
            # The whole point of anchoring: nobody can have collected the item.
            assert reason != "planned_item_already_collected", (
                f"seed {seed}: anchored timing still lost the race to a controller"
            )

    with capsys.disabled():
        print(
            f"\nanchored/{severity}: fired for both on {fired_a}/{len(SEEDS)} "
            f"seeds; non-firings {skipped}"
        )
    assert fired_a >= 0.95 * len(SEEDS), f"only {fired_a}/{len(SEEDS)} fired"
    assert fired_b >= 0.95 * len(SEEDS), f"only {fired_b}/{len(SEEDS)} fired"


def test_anchored_step_is_below_the_anchor_distance() -> None:
    """T < d0 is what guarantees the item is still there when the change fires."""
    checked = 0
    for seed in SEEDS:
        for fraction in (0.25, 0.5, 0.75):
            env = _make_env(seed, "conflicting", anchor_fraction=fraction)
            _, info = env.reset(seed=seed)
            env.close()
            d0 = info["anchor_distance"]
            if d0 is None or info["anchor_fallback"]:
                continue
            step = info["scheduled_change_step"]
            expected = max(1, math.ceil(fraction * d0))
            assert step == (min(expected, d0 - 1) if d0 > 1 else 1)
            assert 1 <= step < d0 or d0 <= 1, (
                f"seed {seed} fraction {fraction}: step {step} not below d0 {d0}"
            )
            assert info["anchor_fraction_used"] == pytest.approx(fraction)
            checked += 1
    assert checked > 0


def test_anchored_random_step_lies_in_the_window() -> None:
    checked = 0
    for seed in SEEDS:
        env = _make_env(seed, "conflicting", mode="anchored_random")
        _, info = env.reset(seed=seed)
        env.close()
        d0 = info["anchor_distance"]
        if d0 is None or info["anchor_fallback"]:
            continue
        low, high = _window_bounds(d0)
        step = info["scheduled_change_step"]
        assert low <= step <= high, (
            f"seed {seed}: step {step} outside [{low}, {high}] for d0 {d0}"
        )
        assert step < d0 or d0 <= 1
        checked += 1
    assert checked > 0


def test_anchored_schedule_is_seed_determined() -> None:
    for seed in SEEDS[:20]:
        first = _make_env(seed, "conflicting", mode="anchored_random")
        second = _make_env(seed, "conflicting", mode="anchored_random")
        _, info_a = first.reset(seed=seed)
        _, info_b = second.reset(seed=seed)
        first.close()
        second.close()
        for key in (
            "scheduled_change_step", "anchor_distance", "planned_replaced_item",
            "planned_replacement",
        ):
            assert info_a[key] == info_b[key], f"seed {seed}: {key} differs"
        assert info_a["intervention_is_matched"] is True


def test_unreachable_anchor_falls_back_to_the_fixed_step() -> None:
    """A layout the anchor item cannot be reached in still gets a change step."""
    env = _make_env(0, "conflicting")
    env.reset(seed=0)
    # Deleting the anchor item's key position makes the distance unmeasurable,
    # which is the only way the fallback is reachable on a connected grid.
    env.key_positions.pop(env.planned_replaced_item, None)
    env._schedule_anchored_change()
    assert env.anchor_fallback is True
    assert env.anchor_distance is None
    assert env._scheduled_change_step == 35
    env.close()


# ---------------------------------------------------------------------------
# Single goal
# ---------------------------------------------------------------------------


def _single_goal_env(
    seed: int, severity: str = "conflicting", mode: TriggerMode = TriggerMode.ANCHORED
) -> DynamicGoalEnv:
    return DynamicGoalEnv(
        grid_size=13,
        num_keys=6,
        layout="four_rooms",
        max_steps=MAX_STEPS,
        goal_change_config=dict(
            mode=mode,
            severity=ChangeSeverity(severity),
            frequency=ChangeFrequency.SINGLE,
            anchor_fraction=0.5,
            anchor_window=ANCHOR_WINDOW,
            decoy_duration=15,
            selection_reference="initial_agent",
        ),
        seed=seed,
    )


def _run_single(env: DynamicGoalEnv, seed: int, target_of) -> Dict[str, object]:
    _, info = env.reset(seed=seed)
    result: Dict[str, object] = {
        "scheduled": info["scheduled_change_step"],
        "anchor_distance": info["anchor_distance"],
        "anchor_fallback": info["anchor_fallback"],
        "planned": info["planned_new_goal"],
        "fired": None,
    }
    for _ in range(MAX_STEPS):
        color = target_of(env)
        actions = ActionDistanceOracle(color).optimal_actions(env.get_grid_state())
        _, _, terminated, truncated, info = env.step(actions[0] if actions else WAIT)
        event = info.get("goal_change_event")
        if event is not None and result["fired"] is None:
            result["fired"] = (event.step, event.old_goal, event.new_goal)
        if terminated or truncated:
            break
    env.close()
    return result


@pytest.mark.parametrize("severity", ["conflicting", "decoy"])
def test_single_goal_anchored_fires_identically_for_both_agents(
    severity: str, capsys
) -> None:
    fired = 0
    for seed in SEEDS:
        towards_goal = _run_single(
            _single_goal_env(seed, severity), seed, lambda env: env.true_goal
        )
        # The second agent walks to a different key, so it stands somewhere else
        # when the change fires.
        elsewhere = _run_single(
            _single_goal_env(seed, severity),
            seed,
            lambda env: next(
                (c for c in env.goal_colors if c != env.true_goal), env.true_goal
            ),
        )
        assert towards_goal["scheduled"] == elsewhere["scheduled"]
        assert towards_goal["planned"] == elsewhere["planned"]
        assert (towards_goal["fired"] is None) == (elsewhere["fired"] is None), (
            f"seed {seed}: {towards_goal['fired']} vs {elsewhere['fired']}"
        )
        if towards_goal["fired"] is not None:
            fired += 1
            assert towards_goal["fired"] == elsewhere["fired"], f"seed {seed}"
            assert towards_goal["fired"][0] == towards_goal["scheduled"]
            assert towards_goal["fired"][2] == towards_goal["planned"]

    with capsys.disabled():
        print(
            f"\nsingle-goal anchored/{severity}: fired for both on "
            f"{fired}/{len(SEEDS)} seeds"
        )
    assert fired >= 0.95 * len(SEEDS), f"only {fired}/{len(SEEDS)} fired"


def test_single_goal_anchored_step_is_below_the_anchor_distance() -> None:
    checked = 0
    for seed in SEEDS:
        env = _single_goal_env(seed)
        _, info = env.reset(seed=seed)
        env.close()
        d0 = info["anchor_distance"]
        if d0 is None or info["anchor_fallback"]:
            continue
        step = info["scheduled_change_step"]
        expected = max(1, math.ceil(0.5 * d0))
        assert step == (min(expected, d0 - 1) if d0 > 1 else 1)
        assert 1 <= step < d0 or d0 <= 1
        checked += 1
    assert checked > 0


def test_single_goal_anchored_random_step_lies_in_the_window() -> None:
    checked = 0
    for seed in SEEDS:
        env = _single_goal_env(seed, mode=TriggerMode.ANCHORED_RANDOM)
        _, info = env.reset(seed=seed)
        env.close()
        d0 = info["anchor_distance"]
        if d0 is None or info["anchor_fallback"]:
            continue
        low, high = _window_bounds(d0)
        assert low <= info["scheduled_change_step"] <= high
        checked += 1
    assert checked > 0
