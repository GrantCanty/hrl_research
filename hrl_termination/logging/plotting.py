"""
Plotting utilities for the HRL termination experiments.

Generates the key figures from the proposal:
1. Responsiveness-stability scatter plot (the centerpiece figure)
2. ROC / precision-recall curves for mismatch detectors
3. Strategy comparison bar charts
4. Detection delay distributions
5. Per-episode timeline plots

Reference: hrl_report.tex Section 9 — Student Split and Metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from hrl_termination.logging.metrics import AggregateMetrics

# Set style
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({
    "figure.figsize": (10, 7),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})


def plot_responsiveness_stability(
    metrics_list: List[AggregateMetrics],
    output_path: Optional[str] = None,
    title: str = "Responsiveness–Stability Trade-off",
) -> plt.Figure:
    """
    The centerpiece scatter plot: regret (responsiveness) vs. switching
    frequency (stability) across all termination strategies.

    Each point represents one strategy. Error bars show ±1 std.

    Parameters
    ----------
    metrics_list : list of AggregateMetrics
        One entry per strategy.
    output_path : str or None
        If set, saves the figure to this path.
    title : str
        Plot title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    colors = sns.color_palette("husl", len(metrics_list))

    for i, m in enumerate(metrics_list):
        # Stability axis counts only β-triggered interruptions: natural option
        # completions are not instability and would otherwise dominate.
        ax.errorbar(
            m.regret_mean,
            m.strategy_switching_frequency_mean,
            xerr=m.regret_std,
            yerr=m.strategy_switching_frequency_std,
            fmt="o",
            markersize=10,
            color=colors[i],
            label=m.termination_strategy,
            capsize=4,
            linewidth=2,
        )

    ax.set_xlabel("Regret (extra primitive actions vs. clairvoyant oracle) →\n(lower = more responsive)")
    ax.set_ylabel("Strategy-Triggered Switches / Episode →\n(lower = more stable)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=10)

    # Add quadrant annotations
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    mid_x = (xlim[0] + xlim[1]) / 2
    mid_y = (ylim[0] + ylim[1]) / 2
    ax.annotate("Ideal\n(responsive & stable)", xy=(xlim[0], ylim[0]),
                fontsize=9, color="green", alpha=0.5,
                ha="left", va="bottom")

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_strategy_comparison(
    metrics_list: List[AggregateMetrics],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Bar chart comparing all strategies across key metrics.

    Four subplots: success rate, mean regret, switching frequency,
    deliberation cost.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    names = [m.termination_strategy for m in metrics_list]
    x = np.arange(len(names))

    # Success rate
    ax = axes[0, 0]
    vals = [m.success_rate for m in metrics_list]
    ax.bar(x, vals, color=sns.color_palette("husl", len(names)))
    ax.set_ylabel("Success Rate")
    ax.set_title("Task Success Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)

    # Mean regret
    ax = axes[0, 1]
    vals = [m.regret_mean for m in metrics_list]
    errs = [m.regret_std for m in metrics_list]
    ax.bar(x, vals, yerr=errs, color=sns.color_palette("husl", len(names)),
           capsize=3)
    ax.set_ylabel("Mean Regret (steps)")
    ax.set_title("Regret vs. Oracle")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)

    # Switching frequency
    ax = axes[1, 0]
    vals = [m.switching_frequency_mean for m in metrics_list]
    errs = [m.switching_frequency_std for m in metrics_list]
    ax.bar(x, vals, yerr=errs, color=sns.color_palette("husl", len(names)),
           capsize=3)
    ax.set_ylabel("Switches / Episode")
    ax.set_title("Switching Frequency")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)

    # Deliberation cost
    ax = axes[1, 1]
    vals = [m.deliberation_cost_mean for m in metrics_list]
    errs = [m.deliberation_cost_std for m in metrics_list]
    ax.bar(x, vals, yerr=errs, color=sns.color_palette("husl", len(names)),
           capsize=3)
    ax.set_ylabel("Deliberation Cost")
    ax.set_title("Cumulative Deliberation Cost")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)

    plt.suptitle("Strategy Comparison", fontsize=16, y=1.02)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_detection_delay_distribution(
    delays_by_detector: Dict[str, List[int]],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Histogram of detection delays for each mismatch detector.

    Parameters
    ----------
    delays_by_detector : dict
        Mapping from detector name to list of detection delays.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for name, delays in delays_by_detector.items():
        if delays:
            ax.hist(delays, bins=20, alpha=0.5, label=name, edgecolor="black")

    ax.set_xlabel("Detection Delay (steps after t*)")
    ax.set_ylabel("Frequency")
    ax.set_title("Detection Delay Distribution by Mismatch Detector")
    ax.legend()
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_roc_curves(
    curves: Dict[str, "object"],
    output_path: Optional[str] = None,
    title: str = "Mismatch Detector ROC",
) -> plt.Figure:
    """
    ROC curves for every mismatch detector over a shared τ grid.

    Parameters
    ----------
    curves : dict
        Mapping detector name → :class:`~hrl_termination.logging.roc.DetectorCurve`.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = sns.color_palette("husl", max(1, len(curves)))

    for i, (name, curve) in enumerate(sorted(curves.items())):
        fpr = [0.0] + list(curve.fpr) + [1.0]
        tpr = [0.0] + list(curve.tpr) + [1.0]
        order = np.argsort(fpr)
        ax.plot(
            np.asarray(fpr)[order], np.asarray(tpr)[order],
            marker="o", markersize=3, linewidth=2, color=colors[i],
            label=f"{name} (AUROC={curve.auroc:.3f})",
        )

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1, label="chance")
    ax.set_xlabel("False Positive Rate\n(steps after compatible/decoy change, and pre-change steps)")
    ax.set_ylabel("True Positive Rate\n(steps under an obsolete option after a conflicting change)")
    ax.set_title(title)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_pr_curves(
    curves: Dict[str, "object"],
    output_path: Optional[str] = None,
    title: str = "Mismatch Detector Precision–Recall",
) -> plt.Figure:
    """Precision–recall curves for every mismatch detector."""
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = sns.color_palette("husl", max(1, len(curves)))

    baseline = None
    for i, (name, curve) in enumerate(sorted(curves.items())):
        order = np.argsort(curve.recall)
        ax.plot(
            np.asarray(curve.recall)[order], np.asarray(curve.precision)[order],
            marker="o", markersize=3, linewidth=2, color=colors[i],
            label=f"{name} (AUPRC={curve.auprc:.3f})",
        )
        total = curve.num_positive + curve.num_negative
        if total:
            baseline = curve.num_positive / total

    if baseline is not None:
        ax.axhline(baseline, color="k", linestyle="--", alpha=0.4, linewidth=1,
                   label=f"positive rate ({baseline:.2f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower left", fontsize=9)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_episode_timeline(
    steps: List[dict],
    goal_changes: List[dict],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Timeline plot for a single episode showing goal changes, mismatch
    scores, and termination events.

    Parameters
    ----------
    steps : list of dict
        Step records (from StepRecord.to_dict()).
    goal_changes : list of dict
        Goal change records.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    timesteps = [s["step"] for s in steps]
    mismatch_scores = [s["mismatch_score"] for s in steps]
    terminations = [s["step"] for s in steps if s["termination_triggered"]]

    # Mismatch score over time
    ax1.plot(timesteps, mismatch_scores, "b-", linewidth=1.5, label="M(s, o, g)")
    for gc in goal_changes:
        ax1.axvline(x=gc["step"], color="red", linestyle="--", alpha=0.7,
                     label="Goal change" if gc == goal_changes[0] else "")
    for t in terminations:
        ax1.axvline(x=t, color="green", linestyle=":", alpha=0.7,
                     label="Termination" if t == terminations[0] else "")
    ax1.set_ylabel("Mismatch Score")
    ax1.set_title("Episode Timeline")
    ax1.legend(loc="upper right")

    # Reward over time
    rewards = [s["reward"] for s in steps]
    cumulative_reward = np.cumsum(rewards)
    ax2.plot(timesteps, cumulative_reward, "g-", linewidth=1.5)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Cumulative Reward")

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_detection_delay_vs_far(
    delay_far_data: Dict[str, Dict[str, List[float]]],
    output_path: Optional[str] = None,
    title: str = "Detection Delay vs. False Alarm Rate (FAR)",
) -> plt.Figure:
    """
    Continuous Operating Curve: Detection Delay (steps after t*) vs. False Alarm Rate.

    Parameters
    ----------
    delay_far_data : dict
        Mapping detector name -> {"far": List[float], "delay": List[float], "tau": List[float]}
    output_path : str or None
        Path to save figure.
    title : str
        Plot title.
    """
    fig, ax = plt.subplots(figsize=(8.5, 6))
    colors = sns.color_palette("husl", max(1, len(delay_far_data)))

    for i, (name, data) in enumerate(sorted(delay_far_data.items())):
        far = np.asarray(data.get("far", []))
        delay = np.asarray(data.get("delay", []))
        if len(far) == 0 or len(delay) == 0:
            continue
        order = np.argsort(far)
        ax.plot(
            far[order], delay[order],
            marker="o", markersize=4, linewidth=2, color=colors[i],
            label=name,
        )

    ax.set_xlabel("False Alarm Rate (FAR)\n(fraction of benign/decoy changes falsely triggered)")
    ax.set_ylabel("Mean Detection Delay (primitive steps after t*)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_xlim(-0.02, 1.02)
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig
