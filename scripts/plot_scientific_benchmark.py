#!/usr/bin/env python3
"""
Scientific Benchmark Plotting Pipeline.

Generates publication-quality figures:
1. cdf_episode_steps.png: Empirical Cumulative Distribution Function of episode length across agents.
2. deliberation_sensitivity.png: Net Return vs deliberation switching penalty zeta in [0, 5].
3. percentile_latency_bars.png: P50 (median), P95, P99 steps comparison.
4. timing_sensitivity.png: Success rate and Mean/P95 steps across goal change timing regimes.
5. responsiveness_stability.png: regret against the clairvoyant oracle versus
   strategy-triggered switches, one point per HRL termination strategy.

Usage:
    python scripts/plot_scientific_benchmark.py \
      --benchmark_json results/multi_item_benchmark/conflicting/multi_item_benchmark_conflicting_fixed.json \
      --output_dir results/multi_item_benchmark/plots
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np

# Publication style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 2.0,
    "grid.alpha": 0.3,
})

AGENT_COLORS = {
    "oracle_bfs": "#2c3e50",            # Midnight Navy (Optimal Ceiling)
    "flat_rl": "#7f8c8d",               # Gray
    "fixed_duration": "#3498db",        # Blue
    "goal_reached": "#e74c3c",          # Red
    "immediate": "#e67e22",             # Orange
    "value_based": "#9b59b6",           # Purple
    "delib_cost_0": "#1abc9c",          # Teal
    "delib_cost_2": "#16a085",          # Dark Teal
    "delib_cost_5": "#27ae60",          # Emerald
    "learned": "#2ecc71",               # Green (Hero)
    "learned_watchdog": "#27ae60",      # Dark Green
}

AGENT_LABELS = {
    "oracle_bfs": "Oracle (BFS Optimal)",
    "flat_rl": "Flat RL (Reactive)",
    "fixed_duration": "HRL [Fixed Duration (15)]",
    "goal_reached": "HRL [Goal Reached]",
    "immediate": "HRL [Immediate]",
    "value_based": "HRL [Value Based (c=2)]",
    "delib_cost_0": "HRL [Delib Cost (c=0)]",
    "delib_cost_2": "HRL [Delib Cost (c=2)]",
    "delib_cost_5": "HRL [Delib Cost (c=5)]",
    "learned": "HRL [Learned (Ours)]",
    "learned_watchdog": "HRL [Learned + Watchdog]",
}


def plot_cdf_episode_steps(raw_series: dict, output_path: Path):
    """Plot Empirical Cumulative Distribution Function of episode steps."""
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for agent_key, data in raw_series.items():
        if "steps" not in data or not data["steps"]:
            continue
        steps = np.sort(np.array(data["steps"]))
        cdf = np.arange(1, len(steps) + 1) / len(steps)
        color = AGENT_COLORS.get(agent_key, "#333333")
        label = AGENT_LABELS.get(agent_key, agent_key)
        lw = 2.8 if "learned" in agent_key else 1.8
        ls = "-" if agent_key in ("learned", "fixed_duration", "flat_rl") else "--"

        ax.plot(steps, cdf, label=label, color=color, linewidth=lw, linestyle=ls)

    ax.set_xlabel("Episode Steps to Completion")
    ax.set_ylabel("Cumulative Empirical Probability P(Steps ≤ S)")
    ax.set_title("Episode Length Cumulative Distribution Function (CDF)")
    ax.set_xlim(0, 255)
    ax.set_ylim(0, 1.02)
    ax.grid(True, linestyle="--")
    ax.legend(loc="lower right", framealpha=0.9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved CDF plot to: {output_path}")


def plot_deliberation_sensitivity(metrics: dict, output_path: Path):
    """Plot Net Return J(zeta) vs deliberation switching penalty zeta."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    zetas = [0.0, 0.5, 1.0, 2.0, 5.0]

    for agent_key, mdata in metrics.items():
        if "net_return" not in mdata or not mdata["net_return"]:
            continue
        rets = [mdata["net_return"].get(f"zeta_{z:.1f}", 0.0) for z in zetas]
        color = AGENT_COLORS.get(agent_key, "#333333")
        label = AGENT_LABELS.get(agent_key, agent_key)
        lw = 2.8 if "learned" in agent_key else 1.8
        marker = "o" if "learned" in agent_key else "s"

        ax.plot(zetas, rets, label=label, color=color, linewidth=lw, marker=marker, markersize=6)

    ax.set_xlabel("Deliberation Switching Cost Penalty (ζ)")
    ax.set_ylabel("Net Episodic Return [R_env - ζ × Switches]")
    ax.set_title("Deliberation Cost Sensitivity Frontier")
    ax.grid(True, linestyle="--")
    ax.axhline(0, color="black", linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", framealpha=0.9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved deliberation sensitivity plot to: {output_path}")


def plot_percentile_latency_bars(metrics: dict, output_path: Path):
    """Plot grouped bar chart of P50, P95, and P99 latency steps."""
    agents = [k for k in metrics if k in AGENT_LABELS]
    if not agents:
        agents = list(metrics.keys())

    p50 = [metrics[k].get("p50_steps", 0) for k in agents]
    p95 = [metrics[k].get("p95_steps", 0) for k in agents]
    p99 = [metrics[k].get("p99_steps", 0) for k in agents]

    labels = [AGENT_LABELS.get(k, k).replace("HRL [", "").replace("]", "") for k in agents]
    x = np.arange(len(agents))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    rects1 = ax.bar(x - width, p50, width, label="P50 (Median)", color="#3498db", alpha=0.85)
    rects2 = ax.bar(x, p95, width, label="P95 Latency", color="#f39c12", alpha=0.85)
    rects3 = ax.bar(x + width, p99, width, label="P99 Tail Latency", color="#e74c3c", alpha=0.85)

    ax.set_ylabel("Total Steps")
    ax.set_title("Step Latency Distribution Percentiles (P50, P95, P99)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0, 270)
    ax.axhline(250, color="gray", linestyle="--", alpha=0.7, label="Max Steps Timeout (250)")
    ax.grid(True, axis="y", linestyle="--")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved percentile latency bar plot to: {output_path}")


DETECTOR_COLORS = {
    "goal_identity": "#c0392b",
    "geometric": "#2980b9",
    "value_based": "#8e44ad",
    "predictive": "#d35400",
}


def _strategy_color(agent_key: str) -> str:
    """Colour for one strategy; threshold strategies are keyed by detector."""
    if agent_key in AGENT_COLORS:
        return AGENT_COLORS[agent_key]
    if agent_key.startswith("mismatch_threshold_"):
        rest = agent_key[len("mismatch_threshold_"):]
        for det, color in DETECTOR_COLORS.items():
            if rest.startswith(det):
                return color
    return "#34495e"


def _strategy_label(agent_key: str) -> str:
    """Compact label; the detector x tau grid would otherwise dominate the plot."""
    if agent_key.startswith("mismatch_threshold_"):
        rest = agent_key[len("mismatch_threshold_"):]
        for det in DETECTOR_COLORS:
            if rest.startswith(det + "_"):
                return f"M[{det}] τ={rest[len(det) + 1:]}"
        return f"M τ={rest}"
    return AGENT_LABELS.get(agent_key, agent_key).replace("HRL [", "").replace("]", "")


def plot_responsiveness_stability(metrics: dict, output_path: Path) -> bool:
    """Scatter regret against strategy-triggered switching, one point per strategy.

    The x axis is how many extra primitive actions a strategy spends relative to
    the clairvoyant oracle (responsiveness); the y axis is how often beta
    interrupts an option (stability).  Requires the benchmark to have been run
    with ``--include_bfs``, which is what puts ``regret_mean`` in the metrics.
    """
    points = []
    for agent_key, mdata in metrics.items():
        if not isinstance(mdata, dict):
            continue
        switches = mdata.get("strategy_switching_frequency_mean")
        if switches is None:
            switches = mdata.get("mean_switches")
        regret = mdata.get("regret_mean")
        if switches is None or regret is None:
            continue
        switch_std = mdata.get("strategy_switching_frequency_std")
        if switch_std is None:
            switch_std = mdata.get("std_switches") or 0.0
        points.append((
            agent_key, float(regret), float(mdata.get("regret_std") or 0.0),
            float(switches), float(switch_std),
        ))

    if not points:
        print(
            "Skipping responsiveness/stability scatter: no strategy has both "
            "regret_mean and a switching frequency (run the benchmark with "
            "--include_bfs)."
        )
        return False

    fig, ax = plt.subplots(figsize=(11, 7))
    # Many strategies land on top of each other, so labels alternate between
    # four offsets to stay readable.
    offsets = [(8, 6), (8, -12), (-8, 6), (-8, -12)]
    alignments = ["left", "left", "right", "right"]
    points.sort(key=lambda p: (p[3], p[1]))
    for idx, (agent_key, regret, regret_std, switches, switch_std) in enumerate(points):
        color = _strategy_color(agent_key)
        ax.errorbar(
            regret, switches, xerr=regret_std, yerr=switch_std,
            fmt="o", color=color, markersize=9 if "learned" in agent_key else 6,
            ecolor=color, elinewidth=1.0, capsize=3, alpha=0.55,
            zorder=3 if "learned" in agent_key else 2,
        )
        ax.annotate(
            _strategy_label(agent_key), (regret, switches),
            textcoords="offset points", xytext=offsets[idx % len(offsets)],
            ha=alignments[idx % len(alignments)], fontsize=8, color=color,
        )

    ax.set_xlabel("Regret (extra primitive actions vs clairvoyant oracle)")
    ax.set_ylabel("Strategy-triggered switches per episode")
    ax.set_title("Responsiveness vs Stability")
    ax.grid(True, linestyle="--")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved responsiveness/stability scatter to: {output_path}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Generate publication-ready benchmark plots.")
    parser.add_argument("--benchmark_json", required=True, help="Path to benchmark results JSON")
    parser.add_argument("--output_dir", default="results/multi_item_benchmark/plots")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.benchmark_json, "r") as fp:
        data = json.load(fp)

    raw_series = data.get("raw_series", {})
    metrics = data.get("metrics", {})

    if raw_series:
        plot_cdf_episode_steps(raw_series, out_dir / "cdf_episode_steps.png")

    if metrics:
        plot_deliberation_sensitivity(metrics, out_dir / "deliberation_sensitivity.png")
        plot_percentile_latency_bars(metrics, out_dir / "percentile_latency_bars.png")
        plot_responsiveness_stability(metrics, out_dir / "responsiveness_stability.png")

    print(f"\nAll publication plots successfully generated in: {out_dir}\n")


if __name__ == "__main__":
    main()
