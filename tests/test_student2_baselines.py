"""
Unit and regression tests for Phase 2 (Student 2) termination baselines and metrics.
"""

from __future__ import annotations

from pathlib import Path
import pytest

from hrl_termination.logging.episode_logger import (
    EpisodeLogger,
    EpisodeRecord,
    OptionSwitchRecord,
    StepRecord,
)
from hrl_termination.logging.metrics import MetricsComputer
from hrl_termination.options.base_option import Option
from hrl_termination.termination.option_critic import OptionCriticTermination
from hrl_termination.termination.trio import TRIOTermination
from scripts.plot_scientific_benchmark import plot_macro_duration_distributions


class MockOption(Option):
    def __init__(self, target_goal: str, is_done: bool = False) -> None:
        self._target = target_goal
        self._done = is_done

    @property
    def name(self) -> str:
        return f"MockOption({self._target})"

    @property
    def target_goal(self) -> str:
        return self._target

    def initiation_set(self, state: dict) -> bool:
        return True

    def policy(self, state: dict) -> int:
        return 0

    def termination(self, state: dict) -> float:
        return 1.0 if self._done else 0.0


def test_option_critic_termination_goal_invariance() -> None:
    oc = OptionCriticTermination()
    opt_running = MockOption("red", is_done=False)
    opt_finished = MockOption("red", is_done=True)

    state = {"agent_pos": (1, 1), "key_positions": {"red": (1, 1), "blue": (5, 5)}}

    # Running option: goal changes to blue, but Option-Critic ignores g and does not terminate
    assert not oc.should_terminate(
        state=state,
        active_option=opt_running,
        current_goal="blue",
        mismatch_signal=1.0,
        step_count=5,
        goal_changed=True,
    )

    # Finished option: terminates naturally
    assert oc.should_terminate(
        state=state,
        active_option=opt_finished,
        current_goal="blue",
        mismatch_signal=1.0,
        step_count=10,
        goal_changed=True,
    )


def test_trio_duration_penalty_decay() -> None:
    trio = TRIOTermination(base_penalty=6.0, decay_lambda=0.8)

    # At t=0, rho = 6.0
    assert trio.regularization_penalty(0) == pytest.approx(6.0)

    # At t=1, rho = 6.0 * 0.8 = 4.8
    assert trio.regularization_penalty(1) == pytest.approx(4.8)

    # At t=5, rho = 6.0 * 0.8^5 = 1.96608
    assert trio.regularization_penalty(5) == pytest.approx(6.0 * (0.8 ** 5))

    # Penalty strictly decreases with step count
    assert trio.regularization_penalty(10) < trio.regularization_penalty(5)


def test_macro_duration_tracking_and_metrics() -> None:
    logger = EpisodeLogger()
    logger.start_episode(0, "red")

    # Option 1 executes steps 0 to 4 (duration 5)
    for step in range(5):
        logger.log_step(StepRecord(
            step=step,
            agent_pos=(1, 1),
            agent_dir=0,
            active_option="NavigateTo(red)",
            current_goal="red",
            goal_changed=False,
        ))

    # Switch at step 5 to blue
    logger.log_option_switch(OptionSwitchRecord(
        step=5,
        old_option="NavigateTo(red)",
        new_option="NavigateTo(blue)",
        reason="termination_strategy",
    ))

    # Option 2 executes steps 5 to 14 (duration 10)
    for step in range(5, 15):
        logger.log_step(StepRecord(
            step=step,
            agent_pos=(2, 2),
            agent_dir=0,
            active_option="NavigateTo(blue)",
            current_goal="blue",
            goal_changed=False,
        ))

    record = logger.end_episode(success=True, total_reward=1.0, oracle_steps=12)

    # Episode had options of lengths 5 and 10
    assert record.macro_durations == [5, 10]
    assert record.total_steps == 15
    assert record.regret == 3

    # Aggregate metrics
    metrics = MetricsComputer.compute([record])
    assert metrics.macro_duration_mean == pytest.approx(7.5)
    assert metrics.macro_duration_p50 == pytest.approx(7.5)
    assert metrics.normalized_regret_mean == pytest.approx(3 / 12)


def test_plot_macro_duration_distributions(tmp_path: Path) -> None:
    metrics = {
        "immediate": {"macro_duration_mean": 1.1, "macro_duration_std": 0.2, "macro_duration_p50": 1.0},
        "fixed_duration": {"macro_duration_mean": 15.0, "macro_duration_std": 0.0, "macro_duration_p50": 15.0},
        "learned": {"macro_duration_mean": 8.4, "macro_duration_std": 2.1, "macro_duration_p50": 8.0},
    }
    out_file = tmp_path / "macro_duration.png"
    plot_macro_duration_distributions(metrics, out_file)
    assert out_file.exists()
