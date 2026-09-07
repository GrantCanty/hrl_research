"""Regression tests for the 2026-09-12 critical scientific-audit fixes."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from hrl_termination.experiments.configs import ExperimentConfig, SweepConfig
from hrl_termination.experiments.runner import ExperimentRunner
from hrl_termination.logging.episode_logger import (
    EpisodeLogger,
    GoalChangeRecord,
    StepRecord,
)
from hrl_termination.oracle.bfs_oracle import BFSOracle
from hrl_termination.termination.learned import LearnedTermination
from scripts.compare_multi_item_agents import _record_regret, _regret_eligibility


def test_single_goal_sweep_reuses_episode_seeds_across_strategies() -> None:
    sweep = SweepConfig(
        termination_strategies=["immediate", "mismatch_threshold"],
        mismatch_types=["goal_identity"],
        mismatch_thresholds=[0.3, 0.7],
        change_severities=["conflicting"],
        base_seed=123,
    )
    configs = sweep.generate_configs()
    assert len(configs) == 3
    assert {config.seed for config in configs} == {123}


def test_wasted_steps_follow_true_validity_and_include_terminating_action() -> None:
    logger = EpisodeLogger()
    logger.start_episode(0, "red")
    logger.log_goal_change(GoalChangeRecord(
        step=2,
        old_goal="red",
        new_goal="blue",
        severity="conflicting",
    ))
    # The action on t* was selected before the post-transition change.
    logger.log_step(StepRecord(
        step=2,
        agent_pos=(1, 1),
        agent_dir=0,
        active_option="NavigateTo(red)",
        current_goal="blue",
        goal_changed=True,
        after_change=True,
        option_invalidated_true=True,
    ))
    # A false announcement may hide the option, but it is not true waste.
    logger.log_step(StepRecord(
        step=3,
        agent_pos=(1, 1),
        agent_dir=0,
        active_option="NavigateTo(red)",
        current_goal="purple",
        goal_changed=False,
        after_change=True,
        option_invalidated_true=False,
        option_invalidated_announced=True,
    ))
    # The primitive action that precedes beta's post-transition decision is
    # still an action executed by the obsolete option and must count.
    logger.log_step(StepRecord(
        step=4,
        agent_pos=(1, 1),
        agent_dir=0,
        active_option="NavigateTo(red)",
        current_goal="blue",
        goal_changed=False,
        after_change=True,
        option_invalidated_true=True,
        termination_triggered=True,
        strategy_termination=True,
    ))
    record = logger.end_episode(False, 0.0, oracle_eligible=False)
    assert record.wasted_steps == 1
    assert record.regret is None


def test_regret_is_masked_and_unequal_episode_arrays_fail_closed() -> None:
    stats: dict = {}
    series = {"steps": [10, 20, 30]}
    values = _record_regret(stats, series, [8, 15, 25], [True, False, True])
    assert values == [2, None, 5]
    assert stats["regret_mean"] == pytest.approx(3.5)
    assert stats["regret_eligible_episodes"] == 2
    assert stats["regret_excluded_episodes"] == 1
    with pytest.raises(ValueError, match="unequal episode arrays"):
        _record_regret({}, {"steps": [1]}, [1, 2])


def test_dynamic_regret_requires_a_matched_anchored_schedule() -> None:
    oracle = {
        "steps": [10, 10, 10],
        "success": [True, True, False],
        "change_fired": [True, True, False],
        "scheduled_change_step": [4, 4, None],
        "clairvoyant": [True, False, False],
    }
    agent = {
        "change_fired": [True, True, False],
        "scheduled_change_step": [4, 4, None],
    }
    assert _regret_eligibility(
        agent,
        oracle,
        oracle_mode="exact",
        goal_change_mode="anchored",
        change_severity="conflicting",
    ) == [True, False, False]
    assert _regret_eligibility(
        agent,
        oracle,
        oracle_mode="exact",
        goal_change_mode="fixed",
        change_severity="conflicting",
    ) == [False, False, False]


def test_legacy_grid_bfs_reports_unreachable_instead_of_zero() -> None:
    walkable = np.zeros((3, 3), dtype=bool)
    walkable[0, 0] = True
    walkable[2, 2] = True
    with pytest.raises(ValueError, match="No grid path"):
        BFSOracle.compute_optimal(
            walkable,
            (0, 0),
            {"red": (2, 2)},
            "red",
        )


def test_legacy_grid_bfs_change_position_has_no_off_by_one() -> None:
    result = BFSOracle.compute_optimal(
        np.ones((4, 4), dtype=bool),
        (0, 0),
        {"red": (3, 0), "blue": (0, 3)},
        "red",
        goal_change_step=1,
        final_goal="blue",
    )
    assert result.path_before_change == [(1, 0)]
    assert result.total_steps == 5


def test_learned_loss_is_unbalanced_on_policy_mean() -> None:
    model = LearnedTermination(lr=0.0)
    for parameter in model.network.parameters():
        parameter.data.zero_()
    features = [np.zeros(model.input_dim, dtype=np.float32) for _ in range(3)]
    loss = model.train_step(features, [0, 0, 1], [1.0, 3.0, 5.0])
    assert loss == pytest.approx(math.log(2.0) * 3.0)


def test_single_goal_event_row_uses_post_transition_state(tmp_path) -> None:
    config = ExperimentConfig(
        intra_option_policy="bfs",
        num_episodes=1,
        max_steps=60,
        goal_change_mode="anchored",
        anchor_fraction=0.5,
        change_severity="conflicting",
        termination_strategy="mismatch_threshold",
        mismatch_type="goal_identity",
        mismatch_threshold=0.5,
        seed=42,
        output_dir=str(tmp_path),
    )
    runner = ExperimentRunner(config)
    runner.run()
    record = runner.logger.all_episodes[0]
    assert record.detection_delay_invalidated == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "steps_ep0.jsonl").read_text().splitlines()
    ]
    event_row = next(row for row in rows if row["goal_changed"])
    assert event_row["after_change"] is True
    assert event_row["option_invalidated_true"] is True
    assert event_row["mismatch_score"] == pytest.approx(1.0)
    assert event_row["active_option"].endswith("(red)")
    assert event_row["current_goal"] != "red"
