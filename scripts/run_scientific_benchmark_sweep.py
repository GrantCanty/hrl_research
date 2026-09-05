#!/usr/bin/env python3
"""
Scientific Multi-Item HRL Benchmark Sweep Runner.

Orchestrates comprehensive multi-seed, multi-timing, multi-severity benchmarks:
1. Sweeps across severities: 'conflicting', 'compatible', 'decoy'
2. Sweeps across timing regimes:
   - Fixed early (tau=15)
   - Fixed mid (tau=35)
   - Fixed late (tau=55)
   - Random interval [10, 60]
   - Progress-conditioned (triggers on item 1 pickup)
3. Evaluates paired episodes across multiple seed blocks.
4. Computes paired statistical tests (Wilcoxon signed-rank & paired t-test) and 95% bootstrap CIs.
5. Aggregates the detection (Student 1) vs decision (Student 2) false-positive
   accounting and the detector AUROC/AUPRC emitted per condition.
6. Saves consolidated JSON and markdown summaries.

Note on switching frequency: ``compare_multi_item_agents.py`` counts only
strategy-triggered terminations (natural option completion breaks its inner loop
before beta is consulted), so every switching number aggregated here is a
beta-attributable interruption, not an option finishing its job.

Usage:
    python scripts/run_scientific_benchmark_sweep.py \
      --dqn_checkpoint checkpoints/primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt \
      --meta_checkpoint checkpoints/meta_policy/meta_policy_dqn.best.pt \
      --learned_checkpoint checkpoints/learned_termination/learned_termination_last_meta.best.pt \
      --num_episodes 100 \
      --output_dir results/scientific_sweep
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.logging.plotting import plot_pr_curves, plot_roc_curves
from hrl_termination.logging.roc import (
    compute_detector_curves,
    curves_to_dict,
    summarize_auc,
)

try:
    from scipy.stats import wilcoxon, ttest_rel
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def bootstrap_ci(data: List[float], num_bootstraps: int = 1000, ci: float = 0.95) -> Dict[str, float]:
    """Compute non-parametric bootstrap confidence interval for the mean."""
    arr = np.array(data, dtype=float)
    if len(arr) == 0:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
    
    boot_means = []
    n = len(arr)
    rng = np.random.default_rng(42)
    for _ in range(num_bootstraps):
        resample = rng.choice(arr, size=n, replace=True)
        boot_means.append(float(np.mean(resample)))
    
    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(boot_means, alpha * 100))
    upper = float(np.percentile(boot_means, (1.0 - alpha) * 100))
    return {"mean": float(np.mean(arr)), "ci_lower": lower, "ci_upper": upper}


def run_single_condition(
    dqn_checkpoint: str,
    meta_checkpoint: str,
    learned_checkpoint: str,
    severity: str,
    mode: str,
    step: int,
    step_range: List[int],
    num_episodes: int,
    seed: int,
    output_dir: Path,
    device: str,
    include_bfs: bool = False,
    mismatch_type: str = "goal_identity",
    mismatch_thresholds: List[float] = (0.3, 0.5, 0.7),
) -> Tuple[Path, Path]:
    """Run one matched condition; return (metrics JSON path, condition dir)."""
    cond_dir = output_dir / f"{severity}_{mode}"
    if mode == "fixed":
        cond_dir = output_dir / f"{severity}_fixed_{step}"

    cond_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "scripts/compare_multi_item_agents.py",
        "--dqn_checkpoint", dqn_checkpoint,
        "--meta_checkpoint", meta_checkpoint,
        "--learned_checkpoint", learned_checkpoint,
        "--num_episodes", str(num_episodes),
        "--seed", str(seed),
        "--change_severity", severity,
        "--goal_change_mode", mode,
        "--output_dir", str(cond_dir),
        "--device", device,
        "--mismatch_type", mismatch_type,
        "--mismatch_thresholds", *[str(t) for t in mismatch_thresholds],
    ]
    if include_bfs:
        cmd.append("--include_bfs")
    if mode == "fixed":
        cmd.extend(["--goal_change_step", str(step)])
    elif mode == "random":
        cmd.extend(["--goal_change_range", str(step_range[0]), str(step_range[1])])

    print(f"\n>>> Running Condition: Severity={severity} | Mode={mode} (Step={step if mode=='fixed' else step_range})")
    subprocess.run(cmd, check=True)

    json_file = cond_dir / f"multi_item_benchmark_{severity}_{mode}.json"
    return json_file, cond_dir


def compute_paired_statistics(raw_series_a: List[float], raw_series_b: List[float]) -> Dict[str, Any]:
    """Compute paired statistical tests between two matched agent series."""
    diffs = np.array(raw_series_a) - np.array(raw_series_b)
    res = {
        "mean_diff": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs)),
    }
    if HAS_SCIPY and len(diffs) > 1:
        try:
            t_stat, p_t = ttest_rel(raw_series_a, raw_series_b)
            res["paired_t_test"] = {"t_stat": float(t_stat), "p_value": float(p_t)}
        except Exception:
            res["paired_t_test"] = None

        try:
            # If all differences are zero, wilcoxon raises ValueError
            if not np.all(diffs == 0):
                w_stat, p_w = wilcoxon(raw_series_a, raw_series_b)
                res["wilcoxon_signed_rank"] = {"w_stat": float(w_stat), "p_value": float(p_w)}
            else:
                res["wilcoxon_signed_rank"] = {"w_stat": 0.0, "p_value": 1.0}
        except Exception:
            res["wilcoxon_signed_rank"] = None
    return res


def extract_fp_summary(
    metrics: Dict[str, Any], reference_strategy: str = "goal_reached"
) -> Dict[str, Any]:
    """Pull the detection/decision false-positive accounting out of one condition.

    Detection FP is a property of the mismatch signal M (per detector, per tau);
    decision FP is a property of beta (per strategy).  Reporting them side by
    side is the point: a detector may fire on a benign change without the
    strategy acting on it, and a strategy may interrupt without M having fired.
    """
    decision: Dict[str, Any] = {}
    detection: Dict[str, Any] = {}
    for agent, stats in metrics.items():
        diag = stats.get("diagnostics")
        if not diag:
            continue
        decision[agent] = {
            "decision_false_positive_rate": diag.get("decision_false_positive_rate"),
            "decision_true_positive_rate": diag.get("decision_true_positive_rate"),
            "decision_delay_mean": diag.get("decision_delay_mean"),
            "decision_delay_std": diag.get("decision_delay_std"),
            "mean_switches": stats.get("mean_switches"),
            "mean_natural_completions": stats.get("mean_natural_completions"),
            "mean_total_terminations": stats.get("mean_total_terminations"),
            "num_benign_episodes": diag.get("num_benign_episodes"),
            "num_conflicting_episodes": diag.get("num_conflicting_episodes"),
        }
        # Detection is a property of M, but it is *observed* along a trajectory;
        # the reference strategy (which never interrupts) is the one tabulated,
        # since under it the option keeps targeting the superseded objective.
        if agent == reference_strategy or (not detection and agent == "goal_reached"):
            detection = diag.get("detection", {})
    if not detection:
        for agent, stats in metrics.items():
            diag = stats.get("diagnostics") or {}
            if diag.get("detection"):
                detection = diag["detection"]
                break
    return {"decision": decision, "detection": detection}


def load_step_records(path: Path) -> List[Dict[str, Any]]:
    """Read one condition's compact detector step log."""
    if not path.is_file():
        return []
    records = []
    with open(path, "r") as fp:
        for line in fp:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _fmt(value: Any, spec: str = ".1%") -> str:
    if value is None:
        return "n/a"
    try:
        return format(value, spec)
    except (TypeError, ValueError):
        return str(value)


def build_markdown_summary(all_results: Dict[str, Any]) -> str:
    """Markdown tables placing detection FP and decision FP side by side."""
    lines: List[str] = ["# Scientific Sweep Summary", ""]

    lines.append("## Detection (Student 1) vs Decision (Student 2) false positives")
    lines.append("")
    lines.append(
        "Detection FP = fraction of benign (compatible/decoy) episodes in which "
        "M crossed tau after t*. Decision FP = fraction of those episodes in "
        "which the termination strategy actually fired a non-natural switch. "
        "Detection rows are measured on the reference trajectory reported by "
        "the per-condition benchmark."
    )
    lines.append("")

    for severity, timings in all_results.items():
        if severity.startswith("_"):
            continue
        for timing, payload in timings.items():
            fp = payload.get("false_positive_summary") or {}
            decision = fp.get("decision", {})
            detection = fp.get("detection", {})
            if not decision and not detection:
                continue
            lines.append(f"### {severity} / {timing}")
            lines.append("")
            lines.append(
                "| Strategy | Decision FP | Decision TP | Decision delay | "
                "Switches/ep (beta) | Natural/ep | Total term/ep |"
            )
            lines.append("|---|---|---|---|---|---|---|")
            for name, d in decision.items():
                delay = (
                    f"{d['decision_delay_mean']:.2f} ± {d['decision_delay_std']:.2f}"
                    if d.get("decision_delay_mean") is not None else "n/a"
                )
                lines.append(
                    f"| {name} | {_fmt(d.get('decision_false_positive_rate'))} | "
                    f"{_fmt(d.get('decision_true_positive_rate'))} | {delay} | "
                    f"{_fmt(d.get('mean_switches'), '.2f')} | "
                    f"{_fmt(d.get('mean_natural_completions'), '.2f')} | "
                    f"{_fmt(d.get('mean_total_terminations'), '.2f')} |"
                )
            lines.append("")
            if detection:
                lines.append(
                    "| Detector | tau | Detection FP | Detection TP | Detection delay |"
                )
                lines.append("|---|---|---|---|---|")
                for det_name, per_tau in sorted(detection.items()):
                    for tau_key, s in per_tau.items():
                        delay = (
                            f"{s['detection_delay_mean']:.2f} ± {s['detection_delay_std']:.2f}"
                            if s.get("detection_delay_mean") is not None else "n/a"
                        )
                        lines.append(
                            f"| {det_name} | {tau_key.replace('tau_', '')} | "
                            f"{_fmt(s.get('detection_false_positive_rate'))} | "
                            f"{_fmt(s.get('detection_true_positive_rate'))} | {delay} |"
                        )
                lines.append("")

    pooled = all_results.get("_pooled_detector_roc") or {}
    if pooled:
        lines.append("## Detector ROC / PR (severities pooled per timing mode)")
        lines.append("")
        lines.append(
            "Per-condition curves are degenerate because one condition runs one "
            "severity; positives (conflicting) and negatives (compatible/decoy) "
            "are therefore pooled across severities within a timing mode. "
            "Figures live in `detector_roc_<timing>/`."
        )
        lines.append("")
        for timing, payload in pooled.items():
            lines.append(f"### {timing} ({payload.get('num_steps')} steps)")
            lines.append("")
            lines.append("| Detector | AUROC | AUPRC | #pos steps | #neg steps |")
            lines.append("|---|---|---|---|---|")
            for det_name, a in sorted((payload.get("auc") or {}).items()):
                lines.append(
                    f"| {det_name} | {_fmt(a.get('auroc'), '.3f')} | "
                    f"{_fmt(a.get('auprc'), '.3f')} | {a.get('num_positive')} | "
                    f"{a.get('num_negative')} |"
                )
            lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run full scientific sweep across seeds, timing, and severities.")
    parser.add_argument("--dqn_checkpoint", required=True)
    parser.add_argument("--meta_checkpoint", required=True)
    parser.add_argument("--learned_checkpoint", required=True)
    parser.add_argument("--num_episodes", type=int, default=100, help="Episodes per condition")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--severities", nargs="+", default=["conflicting", "compatible", "decoy"])
    parser.add_argument("--timing_modes", nargs="+", default=["fixed_early", "fixed_mid", "fixed_late", "random", "progress_conditioned"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--include_bfs", action="store_true", default=False, help="Include BFS Action Oracle ceiling")
    parser.add_argument("--mismatch_type", default="goal_identity",
                        choices=["goal_identity", "geometric", "value_based", "predictive"],
                        help="Detector feeding the termination strategies.")
    parser.add_argument("--mismatch_thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7],
                        help="Tau grid for mismatch_threshold strategies and detection stats.")
    parser.add_argument("--output_dir", default="results/scientific_sweep")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    timing_configs = {
        "fixed_early": ("fixed", 15, [10, 60]),
        "fixed_mid": ("fixed", 35, [10, 60]),
        "fixed_late": ("fixed", 55, [10, 60]),
        "random": ("random", 35, [10, 60]),
        "progress_conditioned": ("progress_conditioned", 35, [10, 60]),
    }

    all_results = {}
    # Detector step logs pooled per timing mode across severities: a single
    # condition holds only one severity, so its own ROC has one class only.
    step_logs: Dict[str, List[Path]] = {}

    for severity in args.severities:
        all_results[severity] = {}
        for t_key in args.timing_modes:
            if t_key not in timing_configs:
                continue
            mode, step, s_range = timing_configs[t_key]
            json_path, cond_dir = run_single_condition(
                dqn_checkpoint=args.dqn_checkpoint,
                meta_checkpoint=args.meta_checkpoint,
                learned_checkpoint=args.learned_checkpoint,
                severity=severity,
                mode=mode,
                step=step,
                step_range=s_range,
                num_episodes=args.num_episodes,
                seed=args.seed,
                output_dir=out_root,
                device=args.device,
                include_bfs=args.include_bfs,
                mismatch_type=args.mismatch_type,
                mismatch_thresholds=args.mismatch_thresholds,
            )
            with open(json_path, "r") as fp:
                data = json.load(fp)

            # Extract metrics & perform paired statistical analysis
            raw = data.get("raw_series", {})
            stat_tests = {}
            if "learned" in raw and "fixed_duration" in raw:
                stat_tests["learned_vs_fixed_steps"] = compute_paired_statistics(
                    raw["learned"]["steps"], raw["fixed_duration"]["steps"]
                )
                stat_tests["learned_vs_fixed_rewards"] = compute_paired_statistics(
                    raw["learned"]["rewards"], raw["fixed_duration"]["rewards"]
                )
            if "learned" in raw and "flat_rl" in raw:
                stat_tests["learned_vs_flat_steps"] = compute_paired_statistics(
                    raw["learned"]["steps"], raw["flat_rl"]["steps"]
                )
            if "learned" in raw and "oracle_bfs" in raw:
                stat_tests["learned_vs_oracle_steps"] = compute_paired_statistics(
                    raw["learned"]["steps"], raw["oracle_bfs"]["steps"]
                )
                stat_tests["learned_vs_oracle_rewards"] = compute_paired_statistics(
                    raw["learned"]["rewards"], raw["oracle_bfs"]["rewards"]
                )

            # Compute bootstrap CIs for key metrics
            ci_data = {}
            for agent, sdict in raw.items():
                ci_data[agent] = {
                    "steps_ci": bootstrap_ci(sdict["steps"]),
                    "rewards_ci": bootstrap_ci(sdict["rewards"]),
                }
                if "regret" in sdict:
                    ci_data[agent]["regret_ci"] = bootstrap_ci(sdict["regret"])

            roc = data.get("detector_roc") or {}
            step_logs.setdefault(t_key, []).append(cond_dir / "detector_steps.jsonl")
            all_results[severity][t_key] = {
                "metrics": data["metrics"],
                "statistical_tests": stat_tests,
                "confidence_intervals": ci_data,
                "false_positive_summary": extract_fp_summary(
                    data["metrics"], data.get("roc_strategy", "goal_reached")
                ),
                "detector_auc": roc.get("auc", {}),
                "roc_reference_strategy": roc.get("reference_strategy"),
                "switching_frequency_definition": data.get(
                    "switching_frequency_definition"
                ),
            }

    # Pooled detector ROC/PR per timing mode (positives come from the
    # conflicting conditions, negatives from the compatible/decoy ones).
    pooled_roc: Dict[str, Any] = {}
    for t_key, paths in step_logs.items():
        records: List[Dict[str, Any]] = []
        for path in paths:
            records.extend(load_step_records(path))
        if not records:
            continue
        detector_names = sorted({d for r in records for d in r.get("scores", {})})
        curves = compute_detector_curves(records, detectors=detector_names)
        pooled_roc[t_key] = {
            "num_steps": len(records),
            "severities_pooled": list(args.severities),
            "auc": summarize_auc(curves),
        }
        roc_dir = out_root / f"detector_roc_{t_key}"
        roc_dir.mkdir(parents=True, exist_ok=True)
        with open(roc_dir / "roc_data.json", "w") as fp:
            json.dump({
                "timing_mode": t_key,
                "severities_pooled": list(args.severities),
                "num_steps": len(records),
                "auc": summarize_auc(curves),
                "curves": curves_to_dict(curves),
            }, fp, indent=2)
        try:
            plot_roc_curves(curves, str(roc_dir / "roc_curves.png"),
                            title=f"Detector ROC — {t_key} (severities pooled)")
            plot_pr_curves(curves, str(roc_dir / "pr_curves.png"),
                           title=f"Detector PR — {t_key} (severities pooled)")
        except Exception as exc:
            print(f"Could not render pooled ROC/PR figures for {t_key}: {exc}")

    all_results["_pooled_detector_roc"] = pooled_roc

    # Save consolidated sweep
    sweep_summary_path = out_root / "scientific_sweep_summary.json"
    with open(sweep_summary_path, "w") as fp:
        json.dump(all_results, fp, indent=2)

    markdown = build_markdown_summary(all_results)
    markdown_path = out_root / "scientific_sweep_summary.md"
    with open(markdown_path, "w") as fp:
        fp.write(markdown)

    print("\n" + markdown)
    print(f"\n{'=' * 95}")
    print(f"CONSOLIDATED SCIENTIFIC SWEEP COMPLETED SUCCESSFULLY!")
    print(f"Summary JSON saved to: {sweep_summary_path}")
    print(f"Markdown summary saved to: {markdown_path}")
    print(f"{'=' * 95}\n")


if __name__ == "__main__":
    main()
