"""The ceiling controller must actually be a ceiling.

The exact planner commits to a globally optimal visiting order over the whole
outstanding set, which under a matched intervention means committing hardest to
the item the change is about to remove — so it was the controller the change
hurt most, and ordinary agents beat it. Under a scheduled change the whole
intervention is fixed at reset, so the oracle can be told about it and plan over
the order the episode ends with. These tests pin the two properties that makes
the ceiling real: knowing the schedule never costs the oracle steps, and the
greedy nearest-item controller never finishes ahead of it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from compare_multi_item_agents import run_bfs_oracle_episode  # noqa: E402

from hrl_termination.envs.multi_item_env import MultiItemEnv  # noqa: E402


SEEDS = list(range(40))
MAX_STEPS = 250


def _env(seed: int, severity: str) -> MultiItemEnv:
    return MultiItemEnv(
        grid_size=13,
        num_keys=4,
        order_length=3,
        layout="four_rooms",
        max_steps=MAX_STEPS,
        goal_change_config=dict(
            change_step_mode="anchored",
            anchor_fraction=0.5,
            severity=severity,
            decoy_duration=10,
            selection_reference="initial_agent",
        ),
        seed=seed,
    )


def _run(seed: int, severity: str, mode: str, clairvoyance: str) -> dict:
    env = _env(seed, severity)
    try:
        (
            success, steps, items, _reward, _after, stalled, waits, clairvoyant,
        ) = run_bfs_oracle_episode(
            env, MAX_STEPS, mode=mode, clairvoyance=clairvoyance
        )
    finally:
        env.close()
    return {
        "success": success,
        "steps": steps,
        "items": items,
        "stalled": stalled,
        "waits": waits,
        "clairvoyant": clairvoyant,
    }


@pytest.mark.parametrize("severity", ["conflicting", "compatible", "decoy"])
def test_schedule_clairvoyance_never_costs_the_exact_oracle_steps(
    severity: str, capsys
) -> None:
    saved: List[int] = []
    no_schedule = 0
    for seed in SEEDS:
        clair = _run(seed, severity, "exact", "schedule")
        blind = _run(seed, severity, "exact", "none")
        assert blind["clairvoyant"] is False
        assert clair["success"] and blind["success"], f"seed {seed}: oracle failed"
        assert clair["stalled"] == 0, f"seed {seed}: oracle stalled"
        if not clair["clairvoyant"]:
            # No unused item met the severity's detour rule, so there is no
            # intervention to know about and the run must be identical.
            no_schedule += 1
            assert _env(seed, severity).reset()[1]["planned_replacement"] is None
            assert clair["steps"] == blind["steps"], f"seed {seed}"
            continue
        assert clair["steps"] <= blind["steps"], (
            f"seed {seed}: clairvoyant {clair['steps']} > non-clairvoyant "
            f"{blind['steps']}"
        )
        saved.append(blind["steps"] - clair["steps"])

    assert saved, "no seed had a schedule to be clairvoyant about"
    with capsys.disabled():
        print(
            f"\nanchored/{severity}: clairvoyance saved the exact oracle "
            f"{sum(saved)} actions over {len(saved)} scheduled seeds "
            f"(max {max(saved)}, seeds improved {sum(1 for s in saved if s > 0)}, "
            f"{no_schedule} seeds had no valid replacement)"
        )


@pytest.mark.parametrize("severity", ["conflicting", "compatible", "decoy"])
def test_greedy_never_beats_the_clairvoyant_exact_oracle(
    severity: str, capsys
) -> None:
    regrets: List[int] = []
    for seed in SEEDS:
        ceiling = _run(seed, severity, "exact", "schedule")
        greedy = _run(seed, severity, "greedy", "schedule")
        # --oracle greedy is never clairvoyant, whatever is requested.
        assert greedy["clairvoyant"] is False
        assert greedy["success"], f"seed {seed}: greedy oracle failed"
        regret = greedy["steps"] - ceiling["steps"]
        assert regret >= 0, (
            f"seed {seed}: greedy {greedy['steps']} beat the ceiling "
            f"{ceiling['steps']} by {-regret} actions"
        )
        regrets.append(regret)

    with capsys.disabled():
        print(
            f"\nanchored/{severity}: greedy regret vs the clairvoyant ceiling "
            f"mean {sum(regrets) / len(regrets):.2f}, max {max(regrets)}, "
            f"negative on {sum(1 for r in regrets if r < 0)} seeds"
        )


def test_decoy_schedule_leaves_the_rewarded_order_alone() -> None:
    """A decoy never moves what is rewarded, so clairvoyance is a no-op there."""
    for seed in SEEDS:
        clair = _run(seed, "decoy", "exact", "schedule")
        blind = _run(seed, "decoy", "exact", "none")
        assert clair["steps"] == blind["steps"], f"seed {seed}"
        assert clair["waits"] == 0


@pytest.mark.parametrize("mode", ["progress_conditioned", "fixed", "random"])
def test_unbinding_schedules_are_not_handed_to_the_oracle(mode: str) -> None:
    """Only a schedule that is guaranteed to fire may reach the ceiling.

    Progress-conditioned timing has no reset-time schedule at all. Fixed and
    random timing have one, but a controller that collects the planned item
    first never sees the change, so an oracle that planned for it would be
    beaten wholesale rather than acting as a ceiling.
    """
    env = MultiItemEnv(
        grid_size=13,
        num_keys=4,
        order_length=3,
        layout="four_rooms",
        max_steps=MAX_STEPS,
        goal_change_config=dict(
            change_step_mode=mode,
            fixed_change_step=25,
            change_step_range=(10, 35),
            severity="conflicting",
            selection_reference="initial_agent",
        ),
        seed=0,
    )
    try:
        *_rest, clairvoyant = run_bfs_oracle_episode(
            env, MAX_STEPS, mode="exact", clairvoyance="schedule"
        )
    finally:
        env.close()
    assert clairvoyant is False
