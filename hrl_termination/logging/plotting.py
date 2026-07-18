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
        ax.errorbar(
            m.regret_mean,
            m.switching_frequency_mean,
            xerr=m.regret_std,
            yerr=m.switching_frequency_std,
            fmt="o",
            markersize=10,
            color=colors[i],
            label=m.termination_strategy,
            capsize=4,
            linewidth=2,
        )

    ax.set_xlabel("Regret (extra steps vs. oracle) →\n(lower = more responsive)")
    ax.set_ylabel("Switching Frequency →\n(lower = more stable)")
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
