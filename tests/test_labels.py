"""Ground-truth labelling for the mismatch detectors.

The labels are keyed on whether the running option still serves the objective
that earns reward, not on the name the generator gave the change.  These tests
pin that rule down, check that the ROC machinery agrees on synthetic data with
known answers, and check that the old keyword form still produces the old label
wherever the two rules agree.
"""

from __future__ import annotations

import numpy as np
import pytest

from hrl_termination.logging.roc import (
    aggregate_event_scores,
    compute_detector_curves,
    label_step,
    label_step_by_severity,
    option_invalidated,
    option_invalidation_flags,
    summarize_auc,
    true_objective,
)


# ---------------------------------------------------------------------------
# label_step
# ---------------------------------------------------------------------------

def test_pre_change_steps_are_negative():
    assert label_step(severity=None, after_change=False) is False
    # Even an already-mismatched option is a negative before any change.
    assert label_step(
        severity="conflicting",
        after_change=False,
        option_invalidated_true=True,
    ) is False


def test_invalidated_after_conflicting_is_positive():
    assert label_step(
        severity="conflicting",
        after_change=True,
        option_invalidated_true=True,
        option_invalidated_announced=True,
    ) is True


def test_conflicting_that_left_the_option_valid_is_negative():
    # The generator replaced unfulfilled_order[0]; the option was pursuing a
    # different outstanding colour, so terminating would be a false positive.
    assert label_step(
        severity="conflicting",
        after_change=True,
        option_invalidated_true=False,
        option_invalidated_announced=False,
    ) is False


def test_decoy_window_with_a_still_valid_option_is_negative():
    # A decoy moves only the announcement: the announced objective no longer
    # lists the pursued item, but the rewarded objective still does.
    assert label_step(
        severity="decoy",
        after_change=True,
        option_invalidated_true=False,
        option_invalidated_announced=True,
        is_decoy=True,
    ) is False


def test_compatible_change_that_removed_the_pursued_item_is_positive():
    assert label_step(
        severity="compatible",
        after_change=True,
        option_invalidated_true=True,
        option_invalidated_announced=True,
    ) is True


def test_option_repointed_is_negative():
    assert label_step(
        severity="conflicting",
        after_change=True,
        option_invalidated_true=False,
    ) is False


def test_no_step_is_excluded_under_the_validity_rule():
    for invalidated in (True, False):
        for severity in ("conflicting", "compatible", "decoy", None):
            label = label_step(
                severity=severity,
                after_change=True,
                option_invalidated_true=invalidated,
            )
            assert label is not None


# ---------------------------------------------------------------------------
# Backwards compatibility with the positional / legacy keyword form
# ---------------------------------------------------------------------------

def test_legacy_positional_call_matches_old_labels_where_rules_agree():
    cases = [
        # (severity, after_change, option_is_obsolete)
        ("conflicting", False, False),   # pre-change  -> negative
        ("conflicting", False, True),    # pre-change  -> negative
        ("conflicting", True, True),     # invalidated -> positive
        ("compatible", True, False),     # option fine -> negative
        ("decoy", True, False),          # option fine -> negative
        ("decoy", True, True),           # decoy never invalidates -> negative
        (None, True, False),             # no change   -> negative
    ]
    for severity, after_change, obsolete in cases:
        old = label_step_by_severity(severity, after_change, obsolete)
        new = label_step(severity, after_change, obsolete)
        assert new == old, (severity, after_change, obsolete)


def test_legacy_call_differs_only_on_the_two_cases_the_fix_targets():
    # A conflicting change that left the option valid used to be excluded and is
    # now an explicit negative.
    assert label_step_by_severity("conflicting", True, False) is None
    assert label_step("conflicting", True, False) is False

    # A compatible change that removed the pursued item used to be a negative
    # and is now a positive.
    assert label_step_by_severity("compatible", True, True) is False
    assert label_step("compatible", True, True) is True


# ---------------------------------------------------------------------------
# Option validity helpers
# ---------------------------------------------------------------------------

def test_option_invalidated_handles_sets_strings_and_emptiness():
    assert option_invalidated("red", ["blue", "green"]) is True
    assert option_invalidated("red", ["red", "green"]) is False
    assert option_invalidated("red", "blue") is True
    assert option_invalidated("red", "red") is False
    # Nothing left to serve is not an invalidation.
    assert option_invalidated("red", []) is False
    assert option_invalidated("red", None) is False


def test_true_objective_prefers_the_published_true_fields():
    state = {
        "unfulfilled_order": ["green"],
        "true_unfulfilled_order": ["red", "green"],
    }
    assert true_objective(state) == ["red", "green"]
    assert true_objective({"current_goal": "green", "true_goal": "red"}) == "red"


def test_true_objective_falls_back_to_the_environment_decoy_bookkeeping():
    class MultiItemStub:
        _decoy_revert_step = 20
        _decoy_original_order = ["red", "blue"]

    state = {
        "unfulfilled_order": ["green", "blue"],
        "collected_items": [],
    }
    assert true_objective(state, MultiItemStub()) == ["red", "blue"]
    inv_true, inv_announced = option_invalidation_flags("red", state, MultiItemStub())
    assert inv_true is False
    assert inv_announced is True

    class GeneratorStub:
        _decoy_active = True
        _decoy_original_goal = "red"

    class SingleGoalStub:
        _goal_generator = GeneratorStub()

    single = {"current_goal": "green"}
    assert true_objective(single, SingleGoalStub()) == "red"
    assert option_invalidation_flags("red", single, SingleGoalStub()) == (False, True)


def test_no_decoy_window_leaves_the_announced_objective_as_the_true_one():
    class MultiItemStub:
        _decoy_revert_step = None
        _decoy_original_order = None

    state = {"unfulfilled_order": ["green"], "collected_items": ["red"]}
    assert true_objective(state, MultiItemStub()) == ["green"]
    assert option_invalidation_flags("red", state, MultiItemStub()) == (True, True)


# ---------------------------------------------------------------------------
# Synthetic ROC with known answers
# ---------------------------------------------------------------------------

def _synthetic_records(num_episodes: int = 6, steps_per_episode: int = 5):
    """Records whose labels alternate, with a perfect and a constant detector."""
    records = []
    for ep in range(num_episodes):
        positive_episode = ep % 2 == 0
        for step in range(steps_per_episode):
            records.append({
                "episode": ep,
                "step": step,
                "after_change": True,
                "event_index": 0,
                "severity": "conflicting" if positive_episode else "compatible",
                "option_invalidated_true": positive_episode,
                "option_invalidated_announced": positive_episode,
                "scores": {
                    "perfect": 0.9 if positive_episode else 0.1,
                    "constant": 0.5,
                },
            })
    return records


def test_perfect_detector_scores_auroc_one_and_constant_one_half():
    curves = compute_detector_curves(_synthetic_records())
    auc = summarize_auc(curves)
    assert auc["perfect"]["auroc_rank"] == pytest.approx(1.0)
    assert auc["perfect"]["auroc"] == pytest.approx(1.0)
    assert auc["constant"]["auroc_rank"] == pytest.approx(0.5)


def test_event_level_and_step_level_agree_on_one_step_events():
    records = _synthetic_records(num_episodes=6, steps_per_episode=1)
    step_auc = summarize_auc(compute_detector_curves(records))
    events = aggregate_event_scores(records)
    assert len(events) == 6
    event_auc = summarize_auc(compute_detector_curves(events))
    for name in ("perfect", "constant"):
        assert event_auc[name]["auroc_rank"] == pytest.approx(
            step_auc[name]["auroc_rank"]
        )
        assert event_auc[name]["num_positive"] == step_auc[name]["num_positive"]
        assert event_auc[name]["num_negative"] == step_auc[name]["num_negative"]


def test_event_level_collapses_long_episodes_to_one_observation_each():
    records = _synthetic_records(num_episodes=4, steps_per_episode=7)
    events = aggregate_event_scores(records)
    assert len(events) == 4
    assert sum(1 for e in events if e["label"]) == 2


def test_event_score_uses_onset_and_window_max_stops_when_repointed():
    # Steps 0-1 run an invalidated option (M high), then the meta-policy
    # re-points and M spikes again for an unrelated reason; the event's score
    # must come from the window before the re-pointing.
    records = [
        {"episode": 0, "step": 0, "after_change": True, "event_index": 0,
         "option_invalidated_true": True, "scores": {"m": 0.4}},
        {"episode": 0, "step": 1, "after_change": True, "event_index": 0,
         "option_invalidated_true": True, "scores": {"m": 0.6}},
        {"episode": 0, "step": 2, "after_change": True, "event_index": 0,
         "option_invalidated_true": False, "scores": {"m": 0.99}},
    ]
    events = aggregate_event_scores(records)
    assert len(events) == 1
    assert events[0]["label"] is True
    assert events[0]["window_length"] == 2
    # Primary inference is fixed at event onset and cannot be contaminated by
    # how long this controller later keeps the option alive.
    assert events[0]["scores"]["m"] == pytest.approx(0.4)
    assert events[0]["window_max_scores"]["m"] == pytest.approx(0.6)
    assert events[0]["score_rule"] == "first_observable_post_change_step"


def test_clustered_bootstrap_reports_an_interval_around_the_point_estimate():
    curves = compute_detector_curves(
        _synthetic_records(num_episodes=10, steps_per_episode=4),
        bootstrap_resamples=100,
        bootstrap_seed=0,
    )
    ci = curves["perfect"].auroc_ci
    assert ci["cluster"] == "episode"
    assert ci["num_clusters"] == 10
    assert ci["ci_lower"] <= ci["point_estimate"] <= ci["ci_upper"]


def test_explicit_none_label_still_excludes_a_record():
    records = _synthetic_records(num_episodes=4, steps_per_episode=2)
    records.append({
        "episode": 99, "step": 0, "label": None, "scores": {"perfect": 0.0,
                                                            "constant": 0.5},
    })
    curves = compute_detector_curves(records)
    total = curves["perfect"].num_positive + curves["perfect"].num_negative
    assert total == 8


def test_average_precision_and_auprc_are_reported_separately():
    curves = compute_detector_curves(_synthetic_records())
    curve = curves["perfect"]
    assert curve.average_precision == pytest.approx(1.0)
    assert "trapezoid" in curve.auprc_definition
    assert "average_precision" in curve.auprc_definition


def test_average_precision_uses_distinct_empirical_scores_and_groups_ties():
    records = [
        {"label": True, "scores": {"m": 0.9}},
        {"label": False, "scores": {"m": 0.8}},
        {"label": True, "scores": {"m": 0.8}},
    ]
    curve = compute_detector_curves(records, detectors=["m"])["m"]
    assert curve.average_precision == pytest.approx(5.0 / 6.0)


# ---------------------------------------------------------------------------
# The episode-level metrics agree with the labelling rule
# ---------------------------------------------------------------------------

def test_single_goal_metrics_use_option_validity_not_severity():
    from hrl_termination.logging.episode_logger import (
        EpisodeRecord,
        GoalChangeRecord,
    )
    from hrl_termination.logging.metrics import MetricsComputer

    def _episode(idx, severity, invalidated, detected, decided):
        return EpisodeRecord(
            episode_id=idx,
            total_steps=10,
            success=True,
            total_reward=1.0,
            initial_goal="red",
            final_goal="blue",
            goal_changes=[GoalChangeRecord(
                step=3, old_goal="red", new_goal="blue", severity=severity,
                is_decoy=(severity == "decoy"),
            )],
            detection_delay=2 if detected else None,
            option_invalidated_true=invalidated,
            option_invalidated_announced=True,
            detection_delay_invalidated=2 if (detected and invalidated) else None,
            detection_while_valid=detected and not invalidated,
            decision_while_invalidated=decided and invalidated,
            decision_while_valid=decided and not invalidated,
        )

    episodes = [
        # A "conflicting" change that never touched the pursued goal: firing
        # on it is a false positive, not a missed detection.
        _episode(0, "conflicting", invalidated=False, detected=True, decided=True),
        # A "compatible" change that removed the pursued goal: firing is right.
        _episode(1, "compatible", invalidated=True, detected=True, decided=True),
    ]
    m = MetricsComputer.compute(episodes)

    assert m.num_invalidating_episodes == 1
    assert m.num_non_invalidating_episodes == 1
    assert m.num_conflicting_not_invalidating == 1
    assert m.num_compatible_invalidating == 1
    assert m.detection_rate == pytest.approx(1.0)
    assert m.detection_false_positive_rate == pytest.approx(1.0)
    assert m.decision_false_positive_rate == pytest.approx(1.0)
    # The severity-name view calls the same run a clean 0% false positive rate.
    assert m.detection_false_positive_rate_by_severity == pytest.approx(1.0)
    assert m.detection_rate_by_severity == pytest.approx(1.0)


def test_metrics_report_zero_rates_when_a_class_is_absent():
    from hrl_termination.logging.metrics import MetricsComputer

    assert MetricsComputer.compute([]).detection_rate == 0.0
    assert np.isclose(MetricsComputer.compute([]).decision_false_positive_rate, 0.0)
