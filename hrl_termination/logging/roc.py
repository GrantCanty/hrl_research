"""
ROC / precision-recall analysis for the mismatch detectors M(s, o, g).

Ground truth for one step
-------------------------
positive
    the step happens after a **conflicting** goal change *and* the active option
    still targets the obsolete objective (single-goal: ``option target !=
    current goal``; multi-item: ``option target not in unfulfilled_order``).
    These are the steps where terminating is the right call.
negative
    every step after a **compatible** or **decoy** change, and every step before
    any change.  These are the steps where terminating is a false positive.
excluded
    steps after a conflicting change at which the option has already been
    re-pointed at the new objective — neither class describes them.

Use :func:`label_step` to build records so both tracks agree on the labelling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


DEFAULT_DETECTORS = ("goal_identity", "geometric", "value_based", "predictive")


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
    num_positive: int = 0
    num_negative: int = 0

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
            "num_positive": self.num_positive,
            "num_negative": self.num_negative,
        }


def label_step(
    severity: Optional[str],
    after_change: bool,
    option_is_obsolete: bool,
) -> Optional[bool]:
    """Ground-truth label for one step, or ``None`` when the step is excluded.

    Parameters
    ----------
    severity : str or None
        Severity of the episode's goal change ("conflicting" / "compatible" /
        "decoy"), or ``None`` if the episode had no change.
    after_change : bool
        Whether this step occurs at or after the change step t*.
    option_is_obsolete : bool
        Whether the active option still targets the superseded objective.
    """
    if not after_change or severity is None:
        return False  # Pre-change steps are negatives.
    if severity == "conflicting":
        return True if option_is_obsolete else None
    return False  # compatible / decoy after the change are negatives.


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


def compute_detector_curves(
    step_records: Iterable[dict],
    detectors: Optional[Sequence[str]] = None,
    num_thresholds: int = 101,
) -> Dict[str, DetectorCurve]:
    """Compute ROC and PR curves plus AUROC/AUPRC for each detector.

    Parameters
    ----------
    step_records : iterable of dict
        Each record must carry ``scores`` (mapping detector name → M value) and
        either a precomputed ``label`` (bool or ``None``) or the fields
        ``severity`` / ``after_change`` / ``option_is_obsolete`` from which
        :func:`label_step` derives one.
    detectors : sequence of str, optional
        Which detectors to score. Defaults to whichever appear in the records.
    num_thresholds : int
        Size of the τ grid spanning [0, 1].
    """
    records = list(step_records)
    if detectors is None:
        seen: List[str] = []
        for rec in records:
            for name in rec.get("scores", {}):
                if name not in seen:
                    seen.append(name)
        detectors = seen or list(DEFAULT_DETECTORS)

    labels: List[Optional[bool]] = []
    for rec in records:
        if "label" in rec:
            labels.append(rec["label"])
        else:
            labels.append(
                label_step(
                    rec.get("severity"),
                    bool(rec.get("after_change", False)),
                    bool(rec.get("option_is_obsolete", False)),
                )
            )

    keep = [i for i, lab in enumerate(labels) if lab is not None]
    label_arr = np.array([bool(labels[i]) for i in keep], dtype=bool)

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
        curves[name] = DetectorCurve(
            detector=name,
            thresholds=thresholds,
            tpr=tpr,
            fpr=fpr,
            precision=precision,
            recall=recall,
            auroc=_auc(roc_x, roc_y),
            auprc=_auc(recall, precision),
            num_positive=n_pos,
            num_negative=n_neg,
        )
    return curves


def curves_to_dict(curves: Dict[str, DetectorCurve]) -> dict:
    """JSON-serialisable view of a curve dictionary."""
    return {name: curve.to_dict() for name, curve in curves.items()}


def summarize_auc(curves: Dict[str, DetectorCurve]) -> Dict[str, Dict[str, float]]:
    """Compact ``{detector: {auroc, auprc, n_pos, n_neg}}`` summary."""
    return {
        name: {
            "auroc": curve.auroc,
            "auprc": curve.auprc,
            "num_positive": curve.num_positive,
            "num_negative": curve.num_negative,
        }
        for name, curve in curves.items()
    }
