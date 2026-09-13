"""
Unit and regression tests for Phase 1 detection baselines and metrics.
"""

from __future__ import annotations

import numpy as np
import pytest

from hrl_termination.logging.metrics import MetricsComputer
from hrl_termination.logging.episode_logger import EpisodeRecord, GoalChangeRecord
from hrl_termination.logging.plotting import plot_detection_delay_vs_far
from hrl_termination.mismatch.cusum import CUSUMChangeDetector
from hrl_termination.mismatch.successor_cosine import SuccessorFeatureCosineDetector
from hrl_termination.options.base_option import Option


class DummyOption(Option):
    def __init__(self, target_goal: str) -> None:
        self._target = target_goal

    @property
    def name(self) -> str:
        return f"DummyOption({self._target})"

    @property
    def target_goal(self) -> str:
        return self._target

    def initiation_set(self, state: dict) -> bool:
        return True

    def policy(self, state: dict) -> int:
        return 0

    def termination(self, state: dict) -> float:
        return 0.0


def test_cusum_detector_accumulation_and_reset() -> None:
    detector = CUSUMChangeDetector(drift=0.1, horizon=2.0)
    opt_red = DummyOption("red")

    state_match = {
        "width": 8, "height": 8,
        "key_positions": {"red": (1, 1), "blue": (6, 6)},
    }
    # Match: score remains 0.0
    score0 = detector.compute(state_match, opt_red, "red")
    assert score0 == 0.0

    # Mismatch: step 1, error=1.0, S = max(0, 0 + 1 - 0.1) = 0.9, score = 0.9/2.0 = 0.45
    score1 = detector.compute(state_match, opt_red, "blue")
    assert score1 == pytest.approx(0.45)

    # Mismatch: step 2, error=1.0, S = max(0, 0.9 + 1 - 0.1) = 1.8, score = 1.8/2.0 = 0.90
    score2 = detector.compute(state_match, opt_red, "blue")
    assert score2 == pytest.approx(0.90)

    # Mismatch: step 3, S = max(0, 1.8 + 1 - 0.1) = 2.7, clipped to 1.0
    score3 = detector.compute(state_match, opt_red, "blue")
    assert score3 == 1.0

    # Decay on match
    score4 = detector.compute(state_match, opt_red, "red")
    assert score4 < 1.0

    # Reset on option boundary
    opt_blue = DummyOption("blue")
    score5 = detector.compute(state_match, opt_blue, "blue")
    assert score5 == 0.0


def test_cusum_detector_multi_item() -> None:
    detector = CUSUMChangeDetector(drift=0.0, horizon=1.0)
    opt_red = DummyOption("red")

    state_multi = {
        "width": 8, "height": 8,
        "key_positions": {"red": (1, 1), "blue": (6, 6), "green": (3, 3)},
        "unfulfilled_order": ["green", "blue"],  # red is not in order
    }
    score1 = detector.compute(state_multi, opt_red, "green")
    assert score1 == 1.0

    opt_green = DummyOption("green")
    score2 = detector.compute(state_multi, opt_green, "green")
    assert score2 == 0.0


def test_successor_feature_cosine_detector() -> None:
    detector = SuccessorFeatureCosineDetector()
    opt_red = DummyOption("red")

    state = {
        "width": 8, "height": 8,
        "key_positions": {"red": (1, 1), "blue": (6, 6), "green": (1, 2)},
    }
    # Identity match -> distance 0.0
    dist_same = detector.compute(state, opt_red, "red")
    assert dist_same == 0.0

    # Different goal -> distance in (0, 1]
    dist_diff = detector.compute(state, opt_red, "blue")
    assert 0.0 < dist_diff <= 1.0

    # Multi-item mode
    state_multi = {
        "width": 8, "height": 8,
        "key_positions": {"red": (1, 1), "blue": (6, 6), "green": (1, 2)},
        "unfulfilled_order": ["red", "blue"],
    }
    # Serving an unfulfilled item -> 0.0
    dist_multi = detector.compute(state_multi, opt_red, "blue")
    assert dist_multi == 0.0


def test_plot_detection_delay_vs_far(tmp_path) -> None:
    delay_far_data = {
        "cusum": {"far": [0.05, 0.1, 0.2], "delay": [3.5, 2.0, 1.2], "tau": [0.8, 0.5, 0.2]},
        "geometric": {"far": [0.08, 0.15, 0.25], "delay": [3.0, 1.8, 1.0], "tau": [0.8, 0.5, 0.2]},
    }
    out_file = tmp_path / "delay_vs_far.png"
    fig = plot_detection_delay_vs_far(delay_far_data, output_path=str(out_file))
    assert out_file.exists()
    assert fig is not None


def test_decoy_suppression_metric() -> None:
    ep_decoy_suppressed = EpisodeRecord(
        episode_id=1, total_steps=10, success=True, total_reward=1.0,
        initial_goal="red", final_goal="red",
        goal_changes=[GoalChangeRecord(step=4, old_goal="red", new_goal="blue", severity="decoy")],
        detection_delay=None,
    )
    ep_decoy_false_trigger = EpisodeRecord(
        episode_id=2, total_steps=10, success=True, total_reward=1.0,
        initial_goal="red", final_goal="red",
        goal_changes=[GoalChangeRecord(step=4, old_goal="red", new_goal="blue", severity="decoy")],
        detection_delay=2,
    )
    metrics = MetricsComputer.compute([ep_decoy_suppressed, ep_decoy_false_trigger])
    assert metrics.decoy_window_suppression_rate == pytest.approx(0.5)
