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
import matplotlib
matplotlib.use("Agg")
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
    "option_critic": "#8e44ad",         # Deep Purple (Bacon et al. 2017)
    "trio": "#d35400",                  # Burnt Orange (Harutyunyan et al. 2019)
    "learned": "#2ecc71",               # Green (Hero)
    "learned_watchdog": "#27ae60",      # Dark Green
}

AGENT_LABELS = {
    "oracle_bfs": "Oracle (BFS Optimal)",
    "flat_rl": "Reactive Navigation",
    "fixed_duration": "HRL [Fixed Duration (15)]",
    "goal_reached": "HRL [Goal Reached]",
    "immediate": "HRL [Immediate]",
    "value_based": "HRL [Value Based (c=2)]",
    "delib_cost_0": "HRL [Delib Cost (c=0)]",
    "delib_cost_2": "HRL [Delib Cost (c=2)]",
    "delib_cost_5": "HRL [Delib Cost (c=5)]",
    "option_critic": "HRL [Option-Critic β(s, o)]",
    "trio": "HRL [TRIO (Time-Regularized)]",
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
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    zetas = [0.0, 0.5, 1.0, 2.0, 5.0]

    # Filter to primary comparison agents to prevent legend overflow
    key_agents = [
        "oracle_bfs",
        "flat_rl",
        "goal_reached",
        "fixed_duration",
        "immediate",
        "value_based",
        "delib_cost_0",
        "delib_cost_2",
        "delib_cost_5",
        "trio",
        "learned",
        "learned_watchdog",
        "mismatch_threshold_cusum_0.5",
    ]

    for agent_key in key_agents:
        if agent_key not in metrics:
            continue
        mdata = metrics[agent_key]
        if not isinstance(mdata, dict) or "net_return" not in mdata or not mdata["net_return"]:
            continue
        rets = [mdata["net_return"].get(f"zeta_{z:.1f}", 0.0) for z in zetas]
        color = _strategy_color(agent_key)
        label = _strategy_label(agent_key)
        lw = 2.6 if "learned" in agent_key else 1.8
        marker = "o" if "learned" in agent_key else ("D" if "oracle" in agent_key else "s")

        ax.plot(zetas, rets, label=label, color=color, linewidth=lw, marker=marker, markersize=5.5)

    ax.set_xlabel("Deliberation Switching Cost Penalty (ζ)")
    ax.set_ylabel("Net Episodic Return [R_env - ζ × Switches]")
    ax.set_title("Deliberation Cost Sensitivity Frontier")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.axhline(0, color="black", linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", ncol=2, fontsize=8.0, framealpha=0.92, labelspacing=0.3, handletextpad=0.4)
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


def plot_macro_duration_distributions(metrics: dict, output_path: Path):
    """Plot macro-action duration (k) comparison across termination strategies.
    
    Validates preservation of temporal abstraction (k >> 1) vs option degeneracy (k -> 1).
    """
    agents = [k for k in metrics if k in AGENT_LABELS and k not in ("oracle_bfs", "flat_rl")]
    if not agents:
        agents = [k for k in metrics if isinstance(metrics[k], dict) and k not in ("oracle_bfs", "flat_rl")]

    means = [float(metrics[k].get("macro_duration_mean", 0.0)) for k in agents]
    stds = [float(metrics[k].get("macro_duration_std", 0.0)) for k in agents]
    p50s = [float(metrics[k].get("macro_duration_p50", 0.0)) for k in agents]
    labels = [AGENT_LABELS.get(k, k).replace("HRL [", "").replace("]", "") for k in agents]
    colors = [AGENT_COLORS.get(k, "#34495e") for k in agents]

    if not means or all(m == 0.0 for m in means):
        return

    x = np.arange(len(agents))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax.scatter(x, p50s, color="black", zorder=5, marker="D", s=40, label="Median (P50)")

    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.8, label="Degeneracy Threshold (k=1)")
    ax.set_ylabel("Macro-Action Duration k (primitive steps)")
    ax.set_title("Temporal Abstraction Preservation: Option Duration Distribution (k)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(True, axis="y", linestyle="--")
    ax.legend(loc="upper right")

    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.annotate(f"{h:.1f}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved macro duration distribution plot to: {output_path}")


DETECTOR_COLORS = {
    "goal_identity": "#c0392b",
    "geometric": "#2980b9",
    "value_based": "#8e44ad",
    "predictive": "#d35400",
    "cusum": "#16a085",
    "successor_cosine": "#d4ac0d",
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


def plot_strategy_success_and_return(metrics: dict, output_path: Path):
    """Plot task success rate and mean environment return across termination strategies."""
    agents = [k for k in metrics if k in AGENT_LABELS]
    if not agents:
        agents = [k for k in metrics if isinstance(metrics[k], dict)]

    success_rates = [float(metrics[k].get("success_rate", 0.0)) for k in agents]
    returns = [float(metrics[k].get("mean_env_reward", 0.0)) for k in agents]
    labels = [_strategy_label(k) for k in agents]
    colors = [_strategy_color(k) for k in agents]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(agents))

    # Success rate
    bars1 = ax1.bar(x, success_rates, color=colors, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax1.set_ylabel("Task Success Rate")
    ax1.set_title("Post-Change Task Success Rate")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax1.set_ylim(0, 1.08)
    ax1.grid(True, axis="y", linestyle="--")
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f"{height*100:.1f}%",
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8)

    # Mean Return
    bars2 = ax2.bar(x, returns, color=colors, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax2.set_ylabel("Mean Environmental Return")
    ax2.set_title("Episodic Return (R_env)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax2.grid(True, axis="y", linestyle="--")
    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(f"{height:.2f}",
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8)

    plt.suptitle("Strategy Performance Comparison (Student 2)", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved strategy success and return plot to: {output_path}")


def plot_timing_sensitivity(timing_data: Dict[str, dict], output_path: Path):
    """Plot Success rate and Mean steps across goal change timing regimes."""
    if not timing_data:
        return
    regimes = list(timing_data.keys())
    common_agents = []
    first_metrics = next(iter(timing_data.values()))
    for k in first_metrics:
        if isinstance(first_metrics[k], dict) and all(k in timing_data[r] for r in regimes):
            common_agents.append(k)

    if not common_agents:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(regimes))
    width = 0.8 / max(1, len(common_agents))

    for idx, agent in enumerate(common_agents):
        color = _strategy_color(agent)
        label = _strategy_label(agent)
        offset = (idx - len(common_agents) / 2 + 0.5) * width

        # Success rates
        succs = [timing_data[r][agent].get("success_rate", 0.0) for r in regimes]
        ax1.bar(x + offset, succs, width, label=label, color=color, alpha=0.85)

        # Mean steps
        steps = [timing_data[r][agent].get("mean_steps", 0.0) for r in regimes]
        ax2.plot(x, steps, marker="o", linewidth=2.0, color=color, label=label)

    ax1.set_xlabel("Goal Change Timing Regime")
    ax1.set_ylabel("Task Success Rate")
    ax1.set_title("Success Rate across Timing Regimes")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes)
    ax1.set_ylim(0, 1.08)
    ax1.grid(True, axis="y", linestyle="--")
    ax1.legend(loc="lower left", fontsize=8)

    ax2.set_xlabel("Goal Change Timing Regime")
    ax2.set_ylabel("Mean Steps to Completion")
    ax2.set_title("Step Efficiency across Timing Regimes")
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes)
    ax2.grid(True, linestyle="--")
    ax2.legend(loc="upper right", fontsize=8)

    plt.suptitle("Timing Regime Sensitivity", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved timing sensitivity plot to: {output_path}")


def plot_responsiveness_stability(metrics: dict, output_path: Path) -> bool:
    """Scatter regret against strategy-triggered switching, one point per strategy.

    The x axis is how many extra primitive actions a strategy spends relative to
    the clairvoyant oracle (responsiveness); the y axis is how often beta
    interrupts an option (stability). Uses 95% confidence intervals (SEM * 1.96)
    so points are cleanly distinguishable rather than dominated by sample variance.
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
        n_episodes = 2975
        if "exposure" in mdata and isinstance(mdata["exposure"], dict):
            n_episodes = mdata["exposure"].get("episodes_with_change", 2975)
        elif "regret_eligible_episodes" in mdata:
            n_episodes = mdata.get("regret_eligible_episodes", 2975)
        n = max(1, int(n_episodes))
        regret_ci = 1.96 * float(mdata.get("regret_std") or 0.0) / np.sqrt(n)
        switch_ci = 1.96 * float(switch_std) / np.sqrt(n)

        points.append((
            agent_key, float(regret), regret_ci,
            float(switches), switch_ci,
        ))

    if not points:
        print(
            "Skipping responsiveness/stability scatter: no strategy has both "
            "regret_mean and a switching frequency."
        )
        return False

    fig, ax = plt.subplots(figsize=(10, 6.2))

    # Core canonical strategies for prominent labeling
    core_offsets = {
        "immediate": ((-10, 10), "right"),
        "delib_cost_2": ((10, -12), "left"),
        "delib_cost_0": ((10, 6), "left"),
        "delib_cost_5": ((12, 10), "left"),
        "mismatch_threshold_cusum_0.5": ((-10, -14), "right"),
        "mismatch_threshold_geometric_0.5": ((10, 10), "left"),
        "trio": ((10, 2), "left"),
        "value_based": ((10, -4), "left"),
        "learned_watchdog": ((10, 8), "left"),
        "learned": ((10, -12), "left"),
        "fixed_duration": ((10, 6), "left"),
        "goal_reached": ((-10, 8), "right"),
    }

    # Plot background points (other threshold variants) first
    for agent_key, regret, r_ci, switches, s_ci in points:
        if agent_key not in core_offsets:
            color = _strategy_color(agent_key)
            ax.errorbar(
                regret, switches, xerr=r_ci, yerr=s_ci,
                fmt="o", color=color, markersize=5,
                ecolor=color, elinewidth=0.8, capsize=2, alpha=0.35,
                zorder=2,
            )

    # Plot core strategies with prominent styling and clean annotations
    for agent_key, regret, r_ci, switches, s_ci in points:
        if agent_key in core_offsets:
            color = _strategy_color(agent_key)
            is_hero = "learned" in agent_key
            marker = "*" if is_hero else ("D" if "goal" in agent_key else "o")
            ms = 11 if is_hero else 7.5
            lw = 1.8 if is_hero else 1.2

            ax.errorbar(
                regret, switches, xerr=r_ci, yerr=s_ci,
                fmt=marker, color=color, markersize=ms,
                ecolor=color, elinewidth=lw, capsize=3.5, alpha=0.95,
                zorder=5 if is_hero else 4,
            )
            offset, alignment = core_offsets[agent_key]
            lbl = _strategy_label(agent_key)
            ax.annotate(
                lbl, (regret, switches),
                textcoords="offset points", xytext=offset,
                ha=alignment, fontsize=8.5, color=color,
                fontweight="bold" if is_hero else "normal",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.75),
            )

    ax.set_xlabel("Signed Oracle Regret (extra actions vs BFS ceiling, mean ± 95% CI)")
    ax.set_ylabel("Strategy-Triggered Switches per Episode (mean ± 95% CI)")
    ax.set_title("Responsiveness vs Stability Trade-Off (Conflicting / Anchored Early, N=2,975)")
    ax.set_xlim(13.5, 27.5)
    ax.set_ylim(-0.5, 7.8)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Annotate Pareto Frontier zone
    ax.annotate(
        "Optimal Trade-Off Zone\n(High Responsiveness, High Stability)",
        xy=(16.2, 1.2), xytext=(14.0, 2.7),
        arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.5),
        fontsize=8.5, color="#27ae60", fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.3", facecolor="#eafaf1", edgecolor="#27ae60", alpha=0.85),
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved responsiveness/stability scatter to: {output_path}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Generate publication-ready benchmark plots.")
    parser.add_argument("--benchmark_json", required=True, help="Path to benchmark results JSON")
    parser.add_argument("--output_dir", default="results/multi_item_benchmark/plots")
    parser.add_argument("--timing_benchmarks", nargs="*", default=None,
                        help="Optional list of benchmark JSON paths across timing regimes to generate timing_sensitivity.png")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.benchmark_json, "r") as fp:
        data = json.load(fp)

    raw_series = data.get("raw_series", {})
    metrics = data.get("metrics", {})
    if not metrics and "conflicting" in data and "anchored_early" in data["conflicting"]:
        metrics = data["conflicting"]["anchored_early"].get("metrics", {})

    if raw_series:
        plot_cdf_episode_steps(raw_series, out_dir / "cdf_episode_steps.png")

    if metrics:
        plot_deliberation_sensitivity(metrics, out_dir / "deliberation_sensitivity.png")
        plot_percentile_latency_bars(metrics, out_dir / "percentile_latency_bars.png")
        plot_strategy_success_and_return(metrics, out_dir / "strategy_success_and_return.png")
        plot_responsiveness_stability(metrics, out_dir / "responsiveness_stability.png")
        plot_macro_duration_distributions(metrics, out_dir / "macro_duration_distribution.png")

    if args.timing_benchmarks:
        timing_data: Dict[str, dict] = {}
        for path_str in args.timing_benchmarks:
            p = Path(path_str)
            if not p.exists():
                continue
            with open(p, "r") as fp:
                t_json = json.load(fp)
            t_label = t_json.get("timing_label") or t_json.get("goal_change_mode") or p.stem
            timing_data[t_label] = t_json.get("metrics", {})
        if timing_data:
            plot_timing_sensitivity(timing_data, out_dir / "timing_sensitivity.png")

    print(f"\nAll publication plots successfully generated in: {out_dir}\n")


if __name__ == "__main__":
    main()
