"""
ROC / precision-recall analysis for the mismatch detectors M(s, o, g).

Ground truth for one step
-------------------------
Labels are keyed on whether the **running option is still useful**, not on the
name the goal-change generator gave the event.  Severity is defined relative to
a list position (``unfulfilled_order[0]`` for conflicting/decoy,
``unfulfilled_order[-1]`` for compatible) while the meta-policy may pursue any
outstanding colour, so the two notions come apart:

* a "conflicting" change can replace an item the option was not pursuing, in
  which case the option remains valid and terminating is *not* the right call;
* a "compatible" change can remove the very item the option was pursuing, in
  which case terminating *is* the right call.

positive
    a step at or after a change at which the active option's target no longer
    serves the **true** objective — the option cannot earn reward any more, so
    terminating is correct.
negative
    every pre-change step, and every post-change step at which the option's
    target still serves the true objective.  This covers decoy windows (a decoy
    only changes what is *announced*, never what is rewarded), compatible
    changes that left the pursued item alone, conflicting changes that replaced
    an item the option was not pursuing, and steps after the option has been
    re-pointed at a valid target.

There is no "excluded" class: every step is either one at which terminating
earns something or one at which it does not.  ``label_step`` still returns
``Optional[bool]`` and ``compute_detector_curves`` still drops ``None`` labels,
so a caller that supplies its own ``label`` may exclude steps if it must.

Statistical unit
----------------
Steps within an episode are strongly correlated and long episodes dominate a
step-pooled curve.  :func:`aggregate_event_scores` collapses each change event
into one observation at event onset.  This is the primary detector endpoint
because it is independent of the controller's later decision and event-window
length.  :func:`bootstrap_auroc_ci` resamples whole episodes rather than steps.

Use :func:`label_step` to build records so both tracks agree on the labelling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_DETECTORS = ("goal_identity", "geometric", "value_based", "predictive")

AUPRC_DEFINITION = (
    "trapezoid over the (recall, precision) points of the tau grid; "
    "average_precision is empirical non-interpolated AP, "
    "sum_n (R_n - R_{n-1}) * P_n at each distinct detector score"
)


# ---------------------------------------------------------------------------
# Objective resolution and option validity
# ---------------------------------------------------------------------------

def announced_objective(state: dict) -> Any:
    """The objective the environment is currently advertising.

    Returns the outstanding-order list on the multi-item track and the current
    goal colour on the single-goal track.
    """
    if "unfulfilled_order" in state or "true_unfulfilled_order" in state:
        return list(state.get("unfulfilled_order", []))
    return state.get("current_goal")


def true_objective(state: dict, env: Any = None) -> Any:
    """The objective that actually earns reward.

    Prefers ``true_unfulfilled_order`` / ``true_goal`` when the environment
    publishes them.  Without those, an active decoy window is undone from the
    environment's own bookkeeping: a decoy is a false announcement, so the
    rewarded objective is the pre-decoy one.
    """
    if "true_unfulfilled_order" in state:
        return list(state["true_unfulfilled_order"])
    if "true_goal" in state:
        return state["true_goal"]

    announced = announced_objective(state)
    if env is None:
        return announced

    if isinstance(announced, list):
        if getattr(env, "_decoy_revert_step", None) is not None:
            original = getattr(env, "_decoy_original_order", None)
            if original:
                collected = set(state.get("collected_items", []))
                return [c for c in original if c not in collected]
        return announced

    generator = getattr(env, "_goal_generator", None)
    if generator is not None and getattr(generator, "_decoy_active", False):
        original_goal = getattr(generator, "_decoy_original_goal", None)
        if original_goal:
            return original_goal
    return announced


def objective_pair(state: dict, env: Any = None) -> Tuple[Any, Any]:
    """``(true, announced)`` objectives for the current step."""
    return true_objective(state, env), announced_objective(state)


def option_invalidated(option_target: Optional[str], objective: Any) -> bool:
    """Whether ``option_target`` fails to serve ``objective``.

    ``objective`` is a single goal colour (single-goal track) or a collection of
    outstanding colours (multi-item track, where the order is a set).  An empty
    or missing objective means there is nothing left to serve, which is not an
    invalidation.
    """
    if objective is None or option_target is None:
        return False
    if isinstance(objective, str):
        return option_target != objective
    outstanding = list(objective)
    if not outstanding:
        return False
    return option_target not in outstanding


def option_invalidation_flags(
    option_target: Optional[str], state: dict, env: Any = None
) -> Tuple[bool, bool]:
    """``(option_invalidated_true, option_invalidated_announced)`` for one step."""
    true_obj, announced_obj = objective_pair(state, env)
    return (
        option_invalidated(option_target, true_obj),
        option_invalidated(option_target, announced_obj),
    )


@dataclass
class DetectorCurve:
    """ROC and PR curves for one detector over a shared τ grid."""
    detector: str
    thresholds: List[float] = field(default_factory=list)
    tpr: List[float] = field(default_factory=list)
    fpr: List[float] = field(default_factory=list)
    precision: List[float] = field(default_factory=list)
    recall: List[float] = field(default_factory=list)
    auroc: float = 0.0
    auprc: float = 0.0
    # Rank (Mann-Whitney) AUROC: the exact area of the empirical ROC, and the
    # statistic the clustered bootstrap resamples.
    auroc_rank: Optional[float] = None
    average_precision: Optional[float] = None
    auprc_definition: str = AUPRC_DEFINITION
    num_positive: int = 0
    num_negative: int = 0
    # Episode-clustered bootstrap CI for ``auroc_rank`` when one was requested.
    auroc_ci: Optional[Dict[str, Any]] = None

    def to_dict(self) -> dict:
        return {
            "detector": self.detector,
            "thresholds": self.thresholds,
            "tpr": self.tpr,
            "fpr": self.fpr,
            "precision": self.precision,
            "recall": self.recall,
            "auroc": self.auroc,
            "auprc": self.auprc,
            "auroc_rank": self.auroc_rank,
            "average_precision": self.average_precision,
            "auprc_definition": self.auprc_definition,
            "num_positive": self.num_positive,
            "num_negative": self.num_negative,
            "auroc_ci": self.auroc_ci,
        }


def label_step(
    severity: Optional[str] = None,
    after_change: bool = False,
    option_is_obsolete: bool = False,
    *,
    option_invalidated_true: Optional[bool] = None,
    option_invalidated_announced: Optional[bool] = None,
    is_decoy: Optional[bool] = None,
) -> Optional[bool]:
    """Ground-truth label for one step.

    Parameters
    ----------
    severity : str or None
        Severity of the episode's change ("conflicting" / "compatible" /
        "decoy"), or ``None`` if no change has happened.  Only used to recover
        the invalidation flag when the caller supplies none.
    after_change : bool
        Whether this step occurs at or after the change step t*.
    option_is_obsolete : bool
        Legacy flag: the active option's target is no longer in the *announced*
        objective.
    option_invalidated_true : bool, optional
        The active option's target does not serve the objective that actually
        earns reward.  This is the field the label is defined on.
    option_invalidated_announced : bool, optional
        The same against the announced objective; recorded for diagnostics and
        used only as a stand-in when the true flag is unavailable.
    is_decoy : bool, optional
        Whether the change was a decoy.  A decoy never changes the rewarded
        objective, so it can only produce negatives.
    """
    if not after_change:
        return False

    if option_invalidated_true is not None:
        return bool(option_invalidated_true)

    # Legacy call: only the announced-objective flag is available.  A decoy is
    # a false announcement, so it cannot invalidate the option; every other
    # severity is judged on the announced flag, which coincides with the true
    # one outside a decoy window.
    decoy = is_decoy if is_decoy is not None else (severity == "decoy")
    if decoy:
        return False
    announced = (
        option_invalidated_announced
        if option_invalidated_announced is not None
        else option_is_obsolete
    )
    return bool(announced)


def label_step_by_severity(
    severity: Optional[str],
    after_change: bool,
    option_is_obsolete: bool,
) -> Optional[bool]:
    """The superseded severity-name rule, kept so the two views can be compared."""
    if not after_change or severity is None:
        return False
    if severity == "conflicting":
        return True if option_is_obsolete else None
    return False


def _record_label(rec: dict) -> Optional[bool]:
    """Label one step record, preferring an explicit ``label`` field."""
    if "label" in rec:
        return rec["label"]
    return label_step(
        rec.get("severity"),
        bool(rec.get("after_change", False)),
        bool(rec.get("option_is_obsolete", False)),
        option_invalidated_true=rec.get("option_invalidated_true"),
        option_invalidated_announced=rec.get("option_invalidated_announced"),
        is_decoy=rec.get("is_decoy"),
    )


def _sweep(scores: np.ndarray, labels: np.ndarray, thresholds: Sequence[float]):
    """Threshold sweep using the detector's own decision rule ``M > τ``."""
    pos = labels
    neg = ~labels
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())

    tpr, fpr, precision, recall = [], [], [], []
    for tau in thresholds:
        predicted = scores > tau
        tp = int((predicted & pos).sum())
        fp = int((predicted & neg).sum())
        tpr.append(tp / n_pos if n_pos else 0.0)
        fpr.append(fp / n_neg if n_neg else 0.0)
        # A threshold that predicts nothing has undefined precision; report 1.0,
        # the convention that keeps the PR curve anchored at recall 0.
        precision.append(tp / (tp + fp) if (tp + fp) else 1.0)
        recall.append(tp / n_pos if n_pos else 0.0)
    return tpr, fpr, precision, recall, n_pos, n_neg


def _auc(x: Sequence[float], y: Sequence[float]) -> float:
    """Trapezoidal area under a curve given in arbitrary x order."""
    if len(x) < 2:
        return 0.0
    order = np.argsort(np.asarray(x, dtype=float))
    xs = np.asarray(x, dtype=float)[order]
    ys = np.asarray(y, dtype=float)[order]
    return float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Empirical non-interpolated AP, grouping tied detector scores."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    tp = fp = 0
    previous_recall = 0.0
    total = 0.0
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        tp += int(sorted_labels[i:j].sum())
        fp += int((~sorted_labels[i:j]).sum())
        recall = tp / n_pos
        precision = tp / (tp + fp)
        total += (recall - previous_recall) * precision
        previous_recall = recall
        i = j
    return float(total)


def _rank_auroc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Exact empirical AUROC via the Mann-Whitney statistic (ties count 0.5)."""
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=float)
    i = 0
    while i < sorted_scores.size:
        j = i
        while j + 1 < sorted_scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank_sum_pos = float(ranks[labels].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_detector_curves(
    step_records: Iterable[dict],
    detectors: Optional[Sequence[str]] = None,
    num_thresholds: int = 101,
    bootstrap_resamples: int = 0,
    bootstrap_seed: int = 0,
    cluster_key: str = "episode",
) -> Dict[str, DetectorCurve]:
    """Compute ROC and PR curves plus AUROC/AUPRC for each detector.

    Parameters
    ----------
    step_records : iterable of dict
        Each record must carry ``scores`` (mapping detector name → M value) and
        either a precomputed ``label`` (bool or ``None``) or the fields
        ``after_change`` / ``option_invalidated_true`` (falling back to
        ``severity`` / ``option_is_obsolete``) from which :func:`label_step`
        derives one.
    detectors : sequence of str, optional
        Which detectors to score. Defaults to whichever appear in the records.
    num_thresholds : int
        Size of the τ grid spanning [0, 1].
    bootstrap_resamples : int
        When > 0, attach an episode-clustered bootstrap CI for the rank AUROC,
        resampling the values of ``cluster_key`` with replacement.
    """
    records = list(step_records)
    if detectors is None:
        seen: List[str] = []
        for rec in records:
            for name in rec.get("scores", {}):
                if name not in seen:
                    seen.append(name)
        detectors = seen or list(DEFAULT_DETECTORS)

    labels: List[Optional[bool]] = [_record_label(rec) for rec in records]

    keep = [i for i, lab in enumerate(labels) if lab is not None]
    label_arr = np.array([bool(labels[i]) for i in keep], dtype=bool)
    clusters = np.array(
        [str(records[i].get(cluster_key, i)) for i in keep], dtype=object
    )

    # The grid starts just below 0 so that τ = 0 (i.e. "any non-zero M fires")
    # is representable and the binary goal_identity detector gets a real
    # operating point rather than a degenerate one.
    thresholds = list(np.linspace(-1e-9, 1.0, num_thresholds))

    curves: Dict[str, DetectorCurve] = {}
    for name in detectors:
        scores = np.array(
            [float(records[i].get("scores", {}).get(name, 0.0)) for i in keep],
            dtype=float,
        )
        if scores.size == 0:
            curves[name] = DetectorCurve(detector=name, thresholds=thresholds)
            continue
        tpr, fpr, precision, recall, n_pos, n_neg = _sweep(
            scores, label_arr, thresholds
        )
        # Close the ROC at (0,0) and (1,1) so AUROC is well defined even when
        # the τ grid does not reach the extreme operating points.
        roc_x = [0.0] + list(fpr) + [1.0]
        roc_y = [0.0] + list(tpr) + [1.0]
        curve = DetectorCurve(
            detector=name,
            thresholds=thresholds,
            tpr=tpr,
            fpr=fpr,
            precision=precision,
            recall=recall,
            auroc=_auc(roc_x, roc_y),
            auprc=_auc(recall, precision),
            auroc_rank=_rank_auroc(scores, label_arr),
            average_precision=_average_precision(scores, label_arr),
            num_positive=n_pos,
            num_negative=n_neg,
        )
        if bootstrap_resamples > 0:
            curve.auroc_ci = bootstrap_auroc_ci(
                scores, label_arr, clusters,
                num_resamples=bootstrap_resamples,
                seed=bootstrap_seed,
                cluster_key=cluster_key,
            )
        curves[name] = curve
    return curves


def bootstrap_auroc_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    clusters: np.ndarray,
    num_resamples: int = 500,
    ci: float = 0.95,
    seed: int = 0,
    cluster_key: str = "episode",
) -> Dict[str, Any]:
    """Bootstrap CI for the rank AUROC, resampling clusters (episodes).

    Steps inside one episode share a trajectory, so resampling steps would
    understate the spread; whole episodes are drawn with replacement instead.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    unique, inverse = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    index_by_cluster = [np.flatnonzero(inverse == k) for k in range(unique.size)]
    rng = np.random.default_rng(seed)
    draws: List[float] = []
    for _ in range(num_resamples):
        picks = rng.integers(0, unique.size, size=unique.size)
        idx = np.concatenate([index_by_cluster[p] for p in picks])
        value = _rank_auroc(scores[idx], labels[idx])
        if value is not None:
            draws.append(value)
    alpha = (1.0 - ci) / 2.0
    return {
        "statistic": "rank_auroc",
        "cluster": cluster_key,
        "num_clusters": int(unique.size),
        "num_resamples": int(num_resamples),
        "num_valid_resamples": len(draws),
        "point_estimate": _rank_auroc(scores, labels),
        "ci_lower": float(np.percentile(draws, alpha * 100)) if draws else None,
        "ci_upper": float(np.percentile(draws, (1.0 - alpha) * 100)) if draws else None,
    }


def aggregate_event_scores(
    step_records: Iterable[dict],
    detectors: Optional[Sequence[str]] = None,
    episode_key: str = "episode",
    event_key: str = "event_index",
) -> List[dict]:
    """Collapse step records into one observation per change event.

    Each event contributes one primary score measured on the first
    post-transition record at which the change is observable.  A maximum over
    the subsequent event window is retained as ``window_max_scores`` for
    latency diagnostics, but is not used for primary AUROC/AP because it
    depends on how long the evaluated controller lets the option persist.  The
    event's label is the option's validity at fire time.

    Records without an event index (pre-change steps) are dropped, so the
    result is one observation per event rather than per step.
    """
    records = [
        rec for rec in step_records
        if rec.get(event_key) is not None and rec.get("after_change", False)
    ]
    if detectors is None:
        seen: List[str] = []
        for rec in records:
            for name in rec.get("scores", {}):
                if name not in seen:
                    seen.append(name)
        detectors = seen or list(DEFAULT_DETECTORS)

    grouped: Dict[Tuple[Any, Any], List[dict]] = {}
    for rec in records:
        grouped.setdefault((rec.get(episode_key), rec[event_key]), []).append(rec)

    events: List[dict] = []
    for (episode, event_index), group in grouped.items():
        group = sorted(group, key=lambda r: r.get("step", 0))
        label = bool(_record_label(group[0]))
        if label:
            # The window closes as soon as the option serves the true objective
            # again; later steps say nothing about this event.
            window = []
            for rec in group:
                if not _record_label(rec):
                    break
                window.append(rec)
        else:
            window = group
        if not window:
            continue
        onset_scores = {
            name: float(window[0].get("scores", {}).get(name, 0.0))
            for name in detectors
        }
        window_max_scores = {
            name: max(
                float(rec.get("scores", {}).get(name, 0.0)) for rec in window
            )
            for name in detectors
        }
        events.append({
            "episode": episode,
            "event_index": event_index,
            "label": label,
            "scores": onset_scores,
            "window_max_scores": window_max_scores,
            "score_rule": "first_observable_post_change_step",
            "severity": window[0].get("severity"),
            "is_decoy": window[0].get("is_decoy"),
            "detour": window[0].get("detour"),
            "window_length": len(window),
            "after_change": True,
        })
    events.sort(key=lambda e: (str(e["episode"]), str(e["event_index"])))
    return events


def curves_to_dict(curves: Dict[str, DetectorCurve]) -> dict:
    """JSON-serialisable view of a curve dictionary."""
    return {name: curve.to_dict() for name, curve in curves.items()}


def summarize_auc(curves: Dict[str, DetectorCurve]) -> Dict[str, Dict[str, Any]]:
    """Compact ``{detector: {auroc, auprc, ...}}`` summary."""
    return {
        name: {
            "auroc": curve.auroc,
            "auprc": curve.auprc,
            "auroc_rank": curve.auroc_rank,
            "average_precision": curve.average_precision,
            "auprc_definition": curve.auprc_definition,
            "num_positive": curve.num_positive,
            "num_negative": curve.num_negative,
            "auroc_ci": curve.auroc_ci,
        }
        for name, curve in curves.items()
    }


def step_and_event_level_roc(
    step_records: Iterable[dict],
    detectors: Optional[Sequence[str]] = None,
    bootstrap_resamples: int = 500,
    bootstrap_seed: int = 0,
) -> Dict[str, Any]:
    """Both statistical units for the same records, with clustered CIs.

    The step-level view pools every labelled step (correlated within an episode,
    and dominated by long episodes); the event-level view contributes one
    observation per change event.  Both carry an episode-clustered bootstrap CI
    for the rank AUROC.
    """
    records = list(step_records)
    step_curves = compute_detector_curves(
        records,
        detectors=detectors,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    event_records = aggregate_event_scores(records, detectors=detectors)
    event_curves = compute_detector_curves(
        event_records,
        detectors=detectors,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    return {
        "auprc_definition": AUPRC_DEFINITION,
        "primary_unit": "change_event",
        "event_score_rule": "first_observable_post_change_step",
        "step_level": {
            "unit": "step",
            "num_observations": len(records),
            "auc": summarize_auc(step_curves),
            "curves": curves_to_dict(step_curves),
        },
        "event_level": {
            "unit": "change_event",
            "num_observations": len(event_records),
            "auc": summarize_auc(event_curves),
            "curves": curves_to_dict(event_curves),
        },
        "primary_auc": summarize_auc(event_curves),
    }
