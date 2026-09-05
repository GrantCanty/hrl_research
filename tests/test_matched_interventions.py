"""Two controllers on one seed must face the same intervention.

The benchmark builds a fresh :class:`MultiItemEnv` per controller with the same
seed, so layout and initial order already match. These tests pin the remaining
half: with ``selection_reference="initial_agent"`` the replaced item, the
replacement colour and the firing step are fixed at reset, so they cannot drift
with the controller's trajectory. ``current_agent`` is kept as the unmatched
comparison.
"""

from __future__ import annotations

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


SEEDS = list(range(30))
CHANGE_STEP = 5
MAX_STEPS = 120


def _make_env(seed: int, severity: str, selection_reference: str) -> MultiItemEnv:
    return MultiItemEnv(
        grid_size=13,
        num_keys=4,
        order_length=3,
        layout="four_rooms",
        max_steps=MAX_STEPS,
        goal_change_config=dict(
            change_step_mode="fixed",
            fixed_change_step=CHANGE_STEP,
            severity=severity,
            decoy_duration=15,
            selection_reference=selection_reference,
        ),
        seed=seed,
    )


def _nearest_first(env: MultiItemEnv) -> Optional[str]:
    """Policy A: always chase the nearest announced outstanding item."""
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
    """Policy B: work the announced order back to front."""
    for color in reversed(env.unfulfilled_order):
        if ActionDistanceOracle(color).distance(env.get_grid_state()) is not None:
            return color
    return None


def _run(env: MultiItemEnv, seed: int, pick_target) -> Dict[str, object]:
    """Roll one scripted controller out and report the intervention it saw."""
    env.reset(seed=seed)
    fired: Optional[dict] = None
    skip_reason: Optional[str] = None
    ended_step = MAX_STEPS
    for _ in range(MAX_STEPS):
        target = pick_target(env)
        if target is None:
            action = 6  # no-op: keep stepping so the trigger still fires
        else:
            actions = ActionDistanceOracle(target).optimal_actions(env.get_grid_state())
            action = actions[0] if actions else 6
        _, _, terminated, truncated, info = env.step(action)
        event = info.get("order_change_event")
        if event is not None and fired is None:
            fired = {
                "step": event.step,
                "old": event.old_goal,
                "new": event.new_goal,
                "detour": event.detour,
            }
        if info.get("goal_change_skipped") and skip_reason is None:
            skip_reason = info["goal_change_skipped"]
        if terminated or truncated:
            ended_step = env.step_count
            break
    if fired is None and skip_reason is None and ended_step < CHANGE_STEP:
        skip_reason = "episode_finished_before_change"
    return {"fired": fired, "skip_reason": skip_reason, "ended_step": ended_step}


@pytest.mark.parametrize("severity", ["conflicting", "decoy"])
def test_initial_agent_gives_both_controllers_the_same_intervention(
    severity: str, capsys
) -> None:
    mismatches: List[str] = []
    fired_both = 0
    skipped: Dict[str, int] = {}
    for seed in SEEDS:
        a = _run(_make_env(seed, severity, "initial_agent"), seed, _nearest_first)
        b = _run(_make_env(seed, severity, "initial_agent"), seed, _last_in_order)

        if a["fired"] is not None and b["fired"] is not None:
            fired_both += 1
            if a["fired"] != b["fired"]:
                mismatches.append(f"seed {seed}: {a['fired']} vs {b['fired']}")
        else:
            # A controller that did not get the intervention must say why.
            for label, run in (("A", a), ("B", b)):
                if run["fired"] is None:
                    assert run["skip_reason"] is not None, (
                        f"seed {seed} controller {label}: no change and no skip reason"
                    )
                    skipped[run["skip_reason"]] = skipped.get(run["skip_reason"], 0) + 1

    with capsys.disabled():
        print(
            f"\ninitial_agent/{severity}: identical intervention on "
            f"{fired_both}/{len(SEEDS)} seeds; non-firings {skipped}"
        )
    assert not mismatches, "interventions differed:\n" + "\n".join(mismatches)
    assert fired_both > 0, "no seed fired for both controllers"
    # Every non-firing is accounted for by a named reason.
    assert all(reason for reason in skipped)


def test_planned_intervention_is_fixed_at_reset_and_seed_determined() -> None:
    for seed in SEEDS:
        first = _make_env(seed, "conflicting", "initial_agent")
        second = _make_env(seed, "conflicting", "initial_agent")
        _, info_a = first.reset(seed=seed)
        _, info_b = second.reset(seed=seed)
        for key in (
            "planned_replaced_item",
            "planned_replacement",
            "planned_detour",
            "planned_severity",
        ):
            assert info_a[key] == info_b[key], f"seed {seed}: {key} differs"
        assert info_a["intervention_is_matched"] is True
        assert info_a["planned_replaced_item"] in info_a["target_order"]
        if info_a["planned_replacement"] is not None:
            assert info_a["planned_replacement"] not in info_a["target_order"]
        first.close()
        second.close()


def test_fired_event_equals_the_plan() -> None:
    for seed in SEEDS:
        env = _make_env(seed, "conflicting", "initial_agent")
        _, info = env.reset(seed=seed)
        planned = (info["planned_replaced_item"], info["planned_replacement"])
        outcome = _run(env, seed, _nearest_first)
        if outcome["fired"] is not None:
            assert (outcome["fired"]["old"], outcome["fired"]["new"]) == planned
            assert outcome["fired"]["step"] == CHANGE_STEP
        env.close()


def test_progress_conditioned_is_not_reported_as_matched() -> None:
    env = MultiItemEnv(
        grid_size=13,
        max_steps=MAX_STEPS,
        goal_change_config=dict(
            change_step_mode="progress_conditioned",
            severity="conflicting",
            selection_reference="initial_agent",
        ),
        seed=0,
    )
    try:
        _, info = env.reset(seed=0)
        # The replacement is still planned at reset; only the timing floats.
        assert info["planned_replaced_item"] is not None
        assert info["intervention_is_matched"] is False
    finally:
        env.close()


def test_current_agent_can_diverge_between_controllers(capsys) -> None:
    """The unmatched reference is what motivates the default; count the drift."""
    differing = 0
    compared = 0
    for seed in SEEDS:
        a = _run(_make_env(seed, "conflicting", "current_agent"), seed, _nearest_first)
        b = _run(_make_env(seed, "conflicting", "current_agent"), seed, _last_in_order)
        if a["fired"] is None or b["fired"] is None:
            continue
        compared += 1
        if a["fired"] != b["fired"]:
            differing += 1

    with capsys.disabled():
        print(
            f"\ncurrent_agent: {differing}/{compared} seeds gave the two "
            "controllers different interventions"
        )
    assert compared > 0
    assert differing > 0, (
        "current_agent produced identical interventions on every seed; the "
        "matched default would then be redundant"
    )


def test_planned_item_already_collected_is_reported_not_substituted() -> None:
    """A controller that already has the planned item is skipped, not retargeted."""
    observed: List[str] = []
    for seed in range(60):
        env = _make_env(seed, "conflicting", "initial_agent")
        _, info = env.reset(seed=seed)
        planned = info["planned_replaced_item"]
        outcome = _run(env, seed, _nearest_first)
        if outcome["skip_reason"] == "planned_item_already_collected":
            observed.append(f"seed {seed} ({planned})")
            assert outcome["fired"] is None
        env.close()

    # The scripted nearest-first controller reaches the planned (nearest) item
    # well before the change step on many seeds, so the skip must be reachable.
    assert observed, "no seed exercised the already-collected skip"


# ---------------------------------------------------------------------------
# Single goal: the generator already has selection_reference; check it holds
# under the progress trigger and the detour-based replacement selection too.
# ---------------------------------------------------------------------------


def _single_goal_env(seed: int, severity: str, reference: str) -> DynamicGoalEnv:
    return DynamicGoalEnv(
        grid_size=9,
        num_keys=4,
        layout="four_rooms",
        max_steps=MAX_STEPS,
        goal_change_config=dict(
            mode=TriggerMode.FIXED_STEP,
            severity=ChangeSeverity(severity),
            frequency=ChangeFrequency.SINGLE,
            fixed_change_step=CHANGE_STEP,
            decoy_duration=15,
            selection_reference=reference,
        ),
        seed=seed,
    )


def _run_single(env: DynamicGoalEnv, seed: int, target_of) -> Optional[tuple]:
    env.reset(seed=seed)
    for _ in range(MAX_STEPS):
        color = target_of(env)
        actions = ActionDistanceOracle(color).optimal_actions(env.get_grid_state())
        _, _, terminated, truncated, info = env.step(actions[0] if actions else 6)
        event = info.get("goal_change_event")
        # The fire lands on CHANGE_STEP; a decoy revert comes later.
        if event is not None and event.step == CHANGE_STEP:
            return (event.step, event.old_goal, event.new_goal, event.detour)
        if terminated or truncated:
            return None
    return None


@pytest.mark.parametrize("severity", ["conflicting", "compatible", "decoy"])
def test_single_goal_initial_agent_is_seed_determined(severity: str) -> None:
    """Two differently-moving agents get the same single-goal change."""
    compared = 0
    for seed in SEEDS:
        towards_goal = _run_single(
            _single_goal_env(seed, severity, "initial_agent"),
            seed,
            lambda env: env.true_goal,
        )
        # The second agent wanders to a different key, so it stands somewhere
        # else when the change fires.
        elsewhere = _run_single(
            _single_goal_env(seed, severity, "initial_agent"),
            seed,
            lambda env: next(
                (c for c in env.goal_colors if c != env.true_goal), env.true_goal
            ),
        )
        if towards_goal is None or elsewhere is None:
            continue
        compared += 1
        assert towards_goal == elsewhere, f"seed {seed}: {towards_goal} vs {elsewhere}"
    assert compared > 0
