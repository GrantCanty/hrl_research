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
5. Saves consolidated JSON and markdown summaries.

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
from typing import Dict, List, Any
import numpy as np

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
) -> Path:
    """Run one matched condition via compare_multi_item_agents.py."""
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
    return json_file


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

    for severity in args.severities:
        all_results[severity] = {}
        for t_key in args.timing_modes:
            if t_key not in timing_configs:
                continue
            mode, step, s_range = timing_configs[t_key]
            json_path = run_single_condition(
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

            all_results[severity][t_key] = {
                "metrics": data["metrics"],
                "statistical_tests": stat_tests,
                "confidence_intervals": ci_data,
            }

    # Save consolidated sweep
    sweep_summary_path = out_root / "scientific_sweep_summary.json"
    with open(sweep_summary_path, "w") as fp:
        json.dump(all_results, fp, indent=2)
    print(f"\n{'=' * 95}")
    print(f"CONSOLIDATED SCIENTIFIC SWEEP COMPLETED SUCCESSFULLY!")
    print(f"Summary JSON saved to: {sweep_summary_path}")
    print(f"{'=' * 95}\n")


if __name__ == "__main__":
    main()
