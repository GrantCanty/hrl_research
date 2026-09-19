#!/usr/bin/env python3
"""
Scientific Multi-Item HRL Benchmark Sweep Runner.

Orchestrates comprehensive multi-seed, multi-timing, multi-severity benchmarks:
1. Sweeps across severities: 'conflicting', 'compatible', 'decoy'
2. Sweeps across timing regimes:
   - Anchored early / mid / late (fires at 0.25 / 0.5 / 0.75 of the action
     distance from the reset pose to the item the change removes)
   - Anchored random (that fraction drawn per seed from [0.25, 0.75])
   - Progress-conditioned (fires on the agent's own progress)
   The legacy fixed_early/fixed_mid/fixed_late/random regimes remain selectable
   by name via --timing_modes but are no longer run by default: under matched
   planning the replaced item is the one nearest the start, so a global fixed
   step arrives after the faster controllers have already collected it and the
   intervention is skipped for them.
3. Evaluates paired episodes across multiple seed blocks.
4. Computes paired statistical tests (Wilcoxon signed-rank & paired t-test) and 95% bootstrap CIs.
5. Aggregates the detection (Student 1) vs decision (Student 2) false-positive
   accounting and the detector AUROC/AUPRC emitted per condition.
6. Saves consolidated JSON and markdown summaries.

Conditions are independent subprocesses, so ``--parallel N`` fans them over a
process pool; each worker runs single-threaded (OMP/MKL/torch) so N workers do
not oversubscribe the machine.  ``--variants manifest.json`` repeats every
condition for each listed (meta_checkpoint, learned_checkpoint) pair, which is
how best-vs-last checkpoints end up side by side in one summary.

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
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from plot_scientific_benchmark import plot_responsiveness_stability
from compare_multi_item_agents import DETECTOR_CLASSES

from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS
from hrl_termination.logging.plotting import plot_pr_curves, plot_roc_curves
from hrl_termination.logging.provenance import build_run_provenance
from hrl_termination.logging.roc import (
    AUPRC_DEFINITION,
    aggregate_event_scores,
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


@dataclass(frozen=True)
class Variant:
    """One checkpoint pairing the whole condition grid is run against."""
    label: str
    meta_checkpoint: str
    learned_checkpoint: str
    # A run without --variants has a single variant that adds no directory level
    # and keeps the summary in its historical severity-first shape.
    labelled: bool = True

    def output_root(self, out_root: Path) -> Path:
        return out_root / self.label if self.labelled else out_root


@dataclass(frozen=True)
class ConditionSpec:
    """Everything one benchmark subprocess needs."""
    variant: Variant
    severity: str
    timing_key: str
    mode: str
    dqn_checkpoint: str
    num_episodes: int
    seed: int
    device: str
    include_bfs: bool
    mismatch_types: Tuple[str, ...]
    mismatch_thresholds: Tuple[float, ...]
    single_thread: bool
    repo_root: str
    key_placement: str = "uniform"
    num_keys: Optional[int] = None
    step: int = 35
    step_range: Tuple[int, int] = (10, 60)
    anchor_fraction: float = 0.5
    anchor_window: Tuple[float, float] = (0.25, 0.75)

    @property
    def name(self) -> str:
        return f"{self.variant.label}/{self.severity}/{self.timing_key}"

    def cond_dir(self, out_root: Path) -> Path:
        root = self.variant.output_root(out_root)
        if self.timing_key in LEGACY_TIMING_KEYS:
            if self.mode == "fixed":
                return root / f"{self.severity}_fixed_{self.step}"
            return root / f"{self.severity}_{self.mode}"
        return root / f"{self.severity}_{self.timing_key}"

    def timing_args(self) -> List[str]:
        """The mode-specific flags this condition passes to the benchmark."""
        if self.mode == "fixed":
            return ["--goal_change_step", str(self.step)]
        if self.mode == "random":
            return [
                "--goal_change_range",
                str(self.step_range[0]), str(self.step_range[1]),
            ]
        if self.mode == "anchored":
            return ["--anchor_fraction", str(self.anchor_fraction)]
        if self.mode == "anchored_random":
            return [
                "--anchor_window",
                str(self.anchor_window[0]), str(self.anchor_window[1]),
            ]
        return []


def load_variants(path: Optional[str]) -> List[Variant]:
    """Read the checkpoint-variant manifest, or return the implicit single one."""
    if not path:
        return []
    with open(path, "r") as fp:
        entries = json.load(fp)
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: expected a non-empty JSON list of variants")
    variants = []
    seen = set()
    for entry in entries:
        for key in ("label", "meta_checkpoint", "learned_checkpoint"):
            if key not in entry:
                raise ValueError(f"{path}: variant entry is missing '{key}': {entry}")
        label = str(entry["label"])
        if label in seen:
            raise ValueError(f"{path}: duplicate variant label '{label}'")
        seen.add(label)
        for key in ("meta_checkpoint", "learned_checkpoint"):
            if not Path(entry[key]).is_file():
                raise FileNotFoundError(
                    f"{path}: variant '{label}' {key} not found: {entry[key]}"
                )
        variants.append(Variant(
            label=label,
            meta_checkpoint=str(entry["meta_checkpoint"]),
            learned_checkpoint=str(entry["learned_checkpoint"]),
        ))
    return variants


def run_single_condition(spec: ConditionSpec, out_root: Path) -> Dict[str, Any]:
    """Run one matched condition in a subprocess and draw its scatter figure.

    Returns a result record; a failure is reported in it rather than raised, so
    one broken condition cannot take the sweep down.
    """
    cond_dir = spec.cond_dir(out_root)
    cond_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(Path(spec.repo_root) / "scripts" / "compare_multi_item_agents.py"),
        "--dqn_checkpoint", spec.dqn_checkpoint,
        "--meta_checkpoint", spec.variant.meta_checkpoint,
        "--learned_checkpoint", spec.variant.learned_checkpoint,
        "--num_episodes", str(spec.num_episodes),
        "--seed", str(spec.seed),
        "--change_severity", spec.severity,
        "--goal_change_mode", spec.mode,
        "--output_dir", str(cond_dir),
        "--device", spec.device,
        "--mismatch_type", *spec.mismatch_types,
        "--mismatch_thresholds", *[str(t) for t in spec.mismatch_thresholds],
        "--key_placement", spec.key_placement,
    ]
    if spec.num_keys is not None:
        cmd.extend(["--num_keys", str(spec.num_keys)])
    if spec.include_bfs:
        cmd.append("--include_bfs")
    if spec.single_thread:
        cmd.append("--single_thread")
    cmd.extend(spec.timing_args())

    env = dict(os.environ)
    if spec.single_thread:
        env.update({
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "HRL_SINGLE_THREAD": "1",
        })

    started = time.time()
    record: Dict[str, Any] = {
        "variant": spec.variant.label,
        "severity": spec.severity,
        "timing_key": spec.timing_key,
        "cond_dir": str(cond_dir),
        "json_path": None,
        "error": None,
    }
    try:
        subprocess.run(cmd, check=True, cwd=spec.repo_root, env=env)
        json_file = cond_dir / f"multi_item_benchmark_{spec.severity}_{spec.mode}.json"
        if not json_file.is_file():
            raise FileNotFoundError(f"benchmark produced no JSON at {json_file}")
        record["json_path"] = str(json_file)
        try:
            with open(json_file, "r") as fp:
                metrics = json.load(fp).get("metrics", {})
            plot_responsiveness_stability(
                metrics, cond_dir / "responsiveness_stability.png"
            )
        except Exception as exc:
            print(f"[{spec.name}] could not render responsiveness scatter: {exc}")
    except subprocess.CalledProcessError as exc:
        record["error"] = f"benchmark exited with status {exc.returncode}"
        record["command"] = " ".join(cmd)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    record["wall_seconds"] = round(time.time() - started, 1)
    return record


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

    The primary rates are keyed on option validity — a positive is a change
    event that actually took the running option's target off the true objective
    — and the older severity-name rates travel alongside under ``*_by_severity``
    with the crosstab that shows how far the two disagree.
    """
    decision: Dict[str, Any] = {}
    detection: Dict[str, Any] = {}
    detection_by_severity: Dict[str, Any] = {}
    crosstab: Dict[str, Any] = {}
    for agent, stats in metrics.items():
        diag = stats.get("diagnostics")
        if not diag:
            continue
        decision[agent] = {
            "decision_false_positive_rate": diag.get("decision_false_positive_rate"),
            "decision_true_positive_rate": diag.get("decision_true_positive_rate"),
            "decision_false_positive_rate_by_severity": diag.get(
                "decision_false_positive_rate_by_severity"
            ),
            "decision_true_positive_rate_by_severity": diag.get(
                "decision_true_positive_rate_by_severity"
            ),
            "decision_delay_mean": diag.get("decision_delay_mean"),
            "decision_delay_std": diag.get("decision_delay_std"),
            "mean_switches": stats.get("mean_switches"),
            "mean_natural_completions": stats.get("mean_natural_completions"),
            "mean_total_terminations": stats.get("mean_total_terminations"),
            "num_invalidating_events": diag.get("num_invalidating_events"),
            "num_non_invalidating_events": diag.get("num_non_invalidating_events"),
            "num_benign_episodes": diag.get("num_benign_episodes"),
            "num_conflicting_episodes": diag.get("num_conflicting_episodes"),
        }
        # Detection is a property of M, but it is *observed* along a trajectory;
        # the reference strategy (which never interrupts) is the one tabulated,
        # since under it the option keeps targeting the superseded objective.
        if agent == reference_strategy or (not detection and agent == "goal_reached"):
            detection = diag.get("detection", {})
            detection_by_severity = diag.get("detection_by_severity", {})
            crosstab = diag.get("severity_validity_crosstab", {})
    if not detection:
        for agent, stats in metrics.items():
            diag = stats.get("diagnostics") or {}
            if diag.get("detection"):
                detection = diag["detection"]
                detection_by_severity = diag.get("detection_by_severity", {})
                crosstab = diag.get("severity_validity_crosstab", {})
                break
    return {
        "decision": decision,
        "detection": detection,
        "detection_by_severity": detection_by_severity,
        "severity_validity_crosstab": crosstab,
    }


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


def normalize_auc(auc_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Blank AUROC/AUPRC for detectors whose steps carry only one class.

    A condition runs a single severity, so it has either no positives or no
    negatives; the area under that curve is undefined, not zero.
    """
    out: Dict[str, Any] = {}
    for name, entry in (auc_summary or {}).items():
        item = dict(entry)
        if not entry.get("num_positive") or not entry.get("num_negative"):
            item["auroc"] = None
            item["auprc"] = None
            item["auroc_rank"] = None
            item["average_precision"] = None
            item["auroc_ci"] = None
        out[name] = item
    return out


def _condition_sections(severity: str, timing: str, payload: Dict[str, Any]) -> List[str]:
    """Decision FP, detection FP, wasted steps and detector AUC for one condition."""
    lines: List[str] = []
    fp = payload.get("false_positive_summary") or {}
    decision = fp.get("decision", {})
    detection = fp.get("detection", {})
    metrics = payload.get("metrics") or {}
    auc = payload.get("detector_auc") or {}
    if not decision and not detection and not auc:
        return lines

    exposure = payload.get("exposure") or {}
    scheduled_means = [
        e["scheduled_change_step_mean"] for e in exposure.values()
        if e.get("scheduled_change_step_mean") is not None
    ]
    header = f"### {severity} / {timing}"
    if scheduled_means:
        header += f" — scheduled change step (mean) {np.mean(scheduled_means):.2f}"
    anchor_means = [
        e["anchor_distance_mean"] for e in exposure.values()
        if e.get("anchor_distance_mean") is not None
    ]
    if anchor_means:
        header += f", anchor distance d0 (mean) {np.mean(anchor_means):.2f}"
    clairvoyance = payload.get("oracle_clairvoyance")
    if clairvoyance:
        header += f", oracle clairvoyance: {clairvoyance}"
        if payload.get("oracle_clairvoyant") is False:
            header += " (no schedule available; ran as none)"
    lines.append(header)
    lines.append("")
    if exposure:
        reasons = sorted({r for e in exposure.values() for r in (e.get("skipped") or {})})
        lines.append(
            "Exposure: episodes in which the order change actually fired, per controller. "
            "A skipped episode contains no change; `planned_item_already_collected` means "
            "this controller collected the planned item before the trigger, `no_*_candidate` "
            "means no unused item met the detour rule (identical for every controller)."
        )
        lines.append("")
        lines.append("| Controller | Changed / total | " + " | ".join(reasons) + (" |" if reasons else ""))
        lines.append("|---|---|" + "---|" * len(reasons))
        for agent, e in exposure.items():
            if agent == "oracle_bfs" and "oracle_exact" in exposure:
                continue
            row = f"| {agent} | {e.get('episodes_with_change', 0)} / {e.get('episodes', 0)} |"
            row += "".join(f" {(e.get('skipped') or {}).get(r, 0)} |" for r in reasons)
            lines.append(row)
        lines.append("")
        changed_only = payload.get("statistical_tests_changed_only") or {}
        if changed_only:
            lines.append(
                "Paired tests restricted to episodes where both controllers experienced the change: "
                + "; ".join(
                    f"{k}: n={v.get('n_episodes')}, mean diff {v.get('mean_diff', 0):.2f}"
                    + (f", Wilcoxon p={v['wilcoxon_signed_rank']['p_value']:.3f}" if v.get('wilcoxon_signed_rank') else "")
                    for k, v in changed_only.items()
                )
            )
            lines.append("")
    crosstab = fp.get("severity_validity_crosstab") or {}
    if crosstab:
        lines.append(
            "Severity name vs option validity (on the reference trajectory): "
            f"{crosstab.get('conflicting_not_invalidating', 0)} of "
            f"{crosstab.get('conflicting_invalidating', 0) + crosstab.get('conflicting_not_invalidating', 0)}"
            " 'conflicting' events left the running option valid; "
            f"{crosstab.get('compatible_invalidating', 0)} of "
            f"{crosstab.get('compatible_invalidating', 0) + crosstab.get('compatible_not_invalidating', 0)}"
            " 'compatible' events removed the pursued item; "
            f"{crosstab.get('decoy_announced_invalidating', 0)} decoy "
            "announcements hid the pursued item without changing what is "
            "rewarded."
        )
        lines.append("")
    if decision:
        lines.append(
            "| Strategy | Decision FP | Decision TP | Decision FP (severity) | "
            "Decision TP (severity) | Decision delay | Switches/ep (beta) | "
            "Natural/ep | Total term/ep |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for name, d in decision.items():
            delay = (
                f"{d['decision_delay_mean']:.2f} ± {d['decision_delay_std']:.2f}"
                if d.get("decision_delay_mean") is not None else "n/a"
            )
            lines.append(
                f"| {name} | {_fmt(d.get('decision_false_positive_rate'))} | "
                f"{_fmt(d.get('decision_true_positive_rate'))} | "
                f"{_fmt(d.get('decision_false_positive_rate_by_severity'))} | "
                f"{_fmt(d.get('decision_true_positive_rate_by_severity'))} | {delay} | "
                f"{_fmt(d.get('mean_switches'), '.2f')} | "
                f"{_fmt(d.get('mean_natural_completions'), '.2f')} | "
                f"{_fmt(d.get('mean_total_terminations'), '.2f')} |"
            )
        lines.append("")

    wasted_rows = [
        (name, st) for name, st in metrics.items()
        if isinstance(st, dict) and st.get("wasted_steps_mean") is not None
    ]
    if wasted_rows:
        lines.append(
            "Wasted steps = primitive actions selected after the change while "
            "the executing option's target was absent from the true rewarded "
            "order; the ratio "
            "divides by the paired oracle's post-change primitive actions."
        )
        lines.append("")
        lines.append(
            "| Strategy | Wasted steps (mean ± std) | Wasted / oracle post-change | Regret |"
        )
        lines.append("|---|---|---|---|")
        for name, st in wasted_rows:
            regret = (
                f"{st['regret_mean']:.2f} ± {st['regret_std']:.2f}"
                if st.get("regret_mean") is not None else "n/a"
            )
            lines.append(
                f"| {name} | {st['wasted_steps_mean']:.2f} ± "
                f"{_fmt(st.get('wasted_steps_std'), '.2f')} | "
                f"{_fmt(st.get('wasted_steps_ratio'), '.3f')} | {regret} |"
            )
        lines.append("")

    if detection:
        detection_sev = fp.get("detection_by_severity") or {}
        lines.append(
            "| Detector | tau | Detection FP | Detection TP | "
            "Detection FP (severity) | Detection TP (severity) | Detection delay |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for det_name, per_tau in sorted(detection.items()):
            for tau_key, s in per_tau.items():
                delay = (
                    f"{s['detection_delay_mean']:.2f} ± {s['detection_delay_std']:.2f}"
                    if s.get("detection_delay_mean") is not None else "n/a"
                )
                sev = (detection_sev.get(det_name) or {}).get(tau_key, {})
                lines.append(
                    f"| {det_name} | {tau_key.replace('tau_', '')} | "
                    f"{_fmt(s.get('detection_false_positive_rate'))} | "
                    f"{_fmt(s.get('detection_true_positive_rate'))} | "
                    f"{_fmt(sev.get('detection_false_positive_rate'))} | "
                    f"{_fmt(sev.get('detection_true_positive_rate'))} | {delay} |"
                )
        lines.append("")

    if auc:
        undefined = any(a.get("auroc") is None for a in auc.values())
        lines.append("| Detector | Event AUROC | Event AUPRC | #pos events | #neg events |")
        lines.append("|---|---|---|---|---|")
        for det_name, a in sorted(auc.items()):
            auroc = "undefined (single class)" if a.get("auroc") is None else f"{a['auroc']:.3f}"
            auprc = "undefined (single class)" if a.get("auprc") is None else f"{a['auprc']:.3f}"
            lines.append(
                f"| {det_name} | {auroc} | {auprc} | {a.get('num_positive')} | "
                f"{a.get('num_negative')} |"
            )
        if undefined:
            lines.append("")
            lines.append(
                "This condition's change events carry only one class, so its own "
                "AUROC/AUPRC are undefined; see the pooled curves below."
            )
        lines.append("")
    return lines


def _pooled_section(pooled: Dict[str, Any], severities: List[str]) -> List[str]:
    lines: List[str] = []
    if not pooled:
        return lines
    lines.append("## Detector ROC / PR (severities pooled per timing mode)")
    lines.append("")
    lines.append(
        "Conditions are pooled across severity names within a timing mode to "
        "increase the number of both option-validity classes. Severity does "
        "not define the label: a positive event actually invalidated the "
        "running option, while a negative event left it valid. "
        "Figures live in `detector_roc_<timing>/`."
    )
    lines.append("")
    lines.append(
        "Steps inside one episode are correlated and long episodes dominate a "
        "step-pooled curve. The primary analysis therefore uses one score per "
        "change event at its first observable post-change state. Window maxima "
        "remain latency diagnostics only. CIs are episode-clustered "
        "bootstraps (500 resamples) of the rank AUROC."
    )
    lines.append("")
    for timing, payload in pooled.items():
        lines.append(
            f"### {timing} ({payload.get('num_steps')} steps, "
            f"{payload.get('num_events')} events)"
        )
        lines.append("")
        lines.append(
            "| Detector | Unit | AUROC (rank) | AUROC 95% CI | AUROC (tau grid) | "
            "AUPRC | AP | #pos | #neg |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for unit_label, key in (("event (primary)", "event_auc"), ("step", "auc")):
            for det_name, a in sorted((payload.get(key) or {}).items()):
                undefined = a.get("auroc") is None
                rank = (
                    "undefined (single class)" if a.get("auroc_rank") is None
                    else f"{a['auroc_rank']:.3f}"
                )
                ci = a.get("auroc_ci") or {}
                ci_text = (
                    "n/a" if ci.get("ci_lower") is None
                    else f"[{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}]"
                )
                auroc = "n/a" if undefined else f"{a['auroc']:.3f}"
                auprc = "n/a" if undefined else f"{a['auprc']:.3f}"
                ap = (
                    "n/a" if a.get("average_precision") is None
                    else f"{a['average_precision']:.3f}"
                )
                lines.append(
                    f"| {det_name} | {unit_label} | {rank} | {ci_text} | {auroc} | "
                    f"{auprc} | {ap} | {a.get('num_positive')} | "
                    f"{a.get('num_negative')} |"
                )
        lines.append("")
        if payload.get("auprc_definition"):
            lines.append(f"AUPRC definition: {payload['auprc_definition']}")
            lines.append("")
    return lines


def build_markdown_summary(
    by_label: Dict[str, Dict[str, Dict[str, Any]]],
    pooled_by_label: Dict[str, Dict[str, Any]],
    errors: List[Dict[str, Any]],
    labelled: bool,
    severities: List[str],
) -> str:
    """Markdown tables placing detection FP and decision FP side by side."""
    lines: List[str] = ["# Scientific Sweep Summary", ""]

    if errors:
        lines.append("## Failed conditions")
        lines.append("")
        lines.append("| Variant | Severity | Timing | Error |")
        lines.append("|---|---|---|---|")
        for err in errors:
            lines.append(
                f"| {err['variant']} | {err['severity']} | {err['timing_key']} | "
                f"{err['error']} |"
            )
        lines.append("")

    lines.append("## Detection (Student 1) vs Decision (Student 2) false positives")
    lines.append("")
    lines.append(
        "Primary rates use the change EVENT as the unit and option validity as "
        "the ground truth: a positive is an event that took the running "
        "option's target off the objective that actually earns reward, so "
        "Detection TP = fraction of those events at which M crossed tau while "
        "the option was invalidated, and Detection FP = fraction of the "
        "remaining events at which M crossed tau while the option was still "
        "valid. Decision TP/FP are the same for beta firing a non-natural "
        "switch."
    )
    lines.append("")
    lines.append(
        "The columns marked *(severity)* keep the older accounting, which "
        "called every conflicting episode a positive and every "
        "compatible/decoy one a negative. The two disagree because severity is "
        "defined against a list position while the meta-policy may pursue any "
        "outstanding colour; the per-condition line above each table counts the "
        "disagreements."
    )
    lines.append("")
    lines.append(
        "Detection rows are measured on the reference trajectory reported by "
        "the per-condition benchmark."
    )
    lines.append("")

    for label, severities_map in by_label.items():
        if labelled:
            lines.append(f"## Variant: {label}")
            lines.append("")
        for severity, timings in severities_map.items():
            for timing, payload in timings.items():
                lines.extend(_condition_sections(severity, timing, payload))
        lines.extend(_pooled_section(pooled_by_label.get(label, {}), severities))

    return "\n".join(lines)


def _pool_detector_roc(
    step_logs: Dict[str, List[Path]],
    out_root: Path,
    severities: List[str],
) -> Dict[str, Any]:
    """Pool one variant's per-condition step logs into a ROC per timing mode."""
    pooled_roc: Dict[str, Any] = {}
    for t_key, paths in step_logs.items():
        records: List[Dict[str, Any]] = []
        for path in paths:
            records.extend(load_step_records(path))
        if not records:
            continue
        detector_names = sorted({d for r in records for d in r.get("scores", {})})
        curves = compute_detector_curves(
            records, detectors=detector_names, bootstrap_resamples=500,
        )
        auc = normalize_auc(summarize_auc(curves))
        event_records = aggregate_event_scores(records, detectors=detector_names)
        event_curves = compute_detector_curves(
            event_records, detectors=detector_names, bootstrap_resamples=500,
        )
        event_auc = normalize_auc(summarize_auc(event_curves))
        pooled_roc[t_key] = {
            "primary_unit": "change_event",
            "event_score_rule": "first_observable_post_change_step",
            "num_steps": len(records),
            "num_events": len(event_records),
            "severities_pooled": list(severities),
            "auprc_definition": AUPRC_DEFINITION,
            "auc": auc,
            "event_auc": event_auc,
            "primary_auc": event_auc,
        }
        roc_dir = out_root / f"detector_roc_{t_key}"
        roc_dir.mkdir(parents=True, exist_ok=True)
        with open(roc_dir / "roc_data.json", "w") as fp:
            json.dump({
                "timing_mode": t_key,
                "severities_pooled": list(severities),
                "num_steps": len(records),
                "num_events": len(event_records),
                "auprc_definition": AUPRC_DEFINITION,
                "auc": auc,
                "curves": curves_to_dict(curves),
                "event_level": {
                    "unit": "change_event",
                    "num_observations": len(event_records),
                    "auc": event_auc,
                    "curves": curves_to_dict(event_curves),
                },
                "primary_unit": "change_event",
                "event_score_rule": "first_observable_post_change_step",
                "primary_auc": event_auc,
            }, fp, indent=2)
        try:
            plot_roc_curves(event_curves, str(roc_dir / "roc_curves.png"),
                            title=f"Event-onset Detector ROC — {t_key}")
            plot_pr_curves(event_curves, str(roc_dir / "pr_curves.png"),
                           title=f"Event-onset Detector PR — {t_key}")
        except Exception as exc:
            print(f"Could not render pooled ROC/PR figures for {t_key}: {exc}")
    return pooled_roc


def aggregate_condition(data: Dict[str, Any]) -> Dict[str, Any]:
    """Paired tests, bootstrap CIs and FP accounting for one condition's JSON."""
    raw = data.get("raw_series", {})
    stat_tests: Dict[str, Any] = {}
    if "learned" in raw and "fixed_duration" in raw:
        stat_tests["learned_vs_fixed_steps"] = compute_paired_statistics(
            raw["learned"]["steps"], raw["fixed_duration"]["steps"]
        )
        stat_tests["learned_vs_fixed_rewards"] = compute_paired_statistics(
            raw["learned"]["rewards"], raw["fixed_duration"]["rewards"]
        )
    if "learned" in raw and "flat_rl" in raw:
        stat_tests["learned_vs_reactive_navigation_steps"] = compute_paired_statistics(
            raw["learned"]["steps"], raw["flat_rl"]["steps"]
        )
    if "learned" in raw and "oracle_bfs" in raw:
        stat_tests["learned_vs_oracle_steps"] = compute_paired_statistics(
            raw["learned"]["steps"], raw["oracle_bfs"]["steps"]
        )
        stat_tests["learned_vs_oracle_rewards"] = compute_paired_statistics(
            raw["learned"]["rewards"], raw["oracle_bfs"]["rewards"]
        )

    # The same paired tests restricted to episodes in which BOTH controllers
    # actually experienced the change (a skipped intervention is a no-change
    # episode, so the all-episode tests above compare mixed populations).
    stat_tests_changed_only: Dict[str, Any] = {}

    def _both_changed(a: str, b: str, field: str):
        fa = raw[a].get("change_fired"); fb = raw[b].get("change_fired")
        if fa is None or fb is None:
            return None, None, 0
        idx = [i for i, (x, y) in enumerate(zip(fa, fb)) if x and y]
        return ([raw[a][field][i] for i in idx], [raw[b][field][i] for i in idx], len(idx))

    for key, (a, b, field) in {
        "learned_vs_fixed_steps": ("learned", "fixed_duration", "steps"),
        "learned_vs_reactive_navigation_steps": ("learned", "flat_rl", "steps"),
        "learned_vs_oracle_steps": ("learned", "oracle_bfs", "steps"),
    }.items():
        if a in raw and b in raw:
            xa, xb, n = _both_changed(a, b, field)
            if xa is not None and n > 1:
                stat_tests_changed_only[key] = {**compute_paired_statistics(xa, xb), "n_episodes": n}

    ci_data: Dict[str, Any] = {}
    for agent, sdict in raw.items():
        ci_data[agent] = {
            "steps_ci": bootstrap_ci(sdict["steps"]),
            "rewards_ci": bootstrap_ci(sdict["rewards"]),
        }
        if "regret" in sdict:
            ci_data[agent]["regret_ci"] = bootstrap_ci(sdict["regret"])

    roc = data.get("detector_roc") or {}
    exposure = {
        agent: (data["metrics"].get(agent) or {}).get("exposure")
        for agent in data["metrics"]
        if (data["metrics"].get(agent) or {}).get("exposure") is not None
    }
    return {
        "metrics": data["metrics"],
        "exposure": exposure,
        "statistical_tests": stat_tests,
        "statistical_tests_changed_only": stat_tests_changed_only,
        "confidence_intervals": ci_data,
        "false_positive_summary": extract_fp_summary(
            data["metrics"], data.get("roc_strategy", "goal_reached")
        ),
        "detector_auc": normalize_auc(
            roc.get("primary_auc") or (roc.get("event_level") or {}).get("auc", {})
        ),
        "detector_auc_unit": "change_event",
        "roc_reference_strategy": roc.get("reference_strategy"),
        "timing_label": data.get("timing_label"),
        "oracle_clairvoyance": data.get("oracle_clairvoyance"),
        "oracle_clairvoyant": (
            (data["metrics"].get("oracle_exact") or {}).get("oracle_clairvoyant")
        ),
        "pre_change_waits_total": (
            (data["metrics"].get("oracle_exact") or {}).get("pre_change_waits_total")
        ),
        "mismatch_types": data.get("mismatch_types"),
        "strategy_detectors": data.get("strategy_detectors"),
        "switching_frequency_definition": data.get(
            "switching_frequency_definition"
        ),
        "wasted_steps_definition": data.get("wasted_steps_definition"),
        "baseline_semantics": data.get("baseline_semantics"),
        "intervention_manifest": data.get("intervention_manifest"),
        "provenance": data.get("provenance"),
    }


# Each entry is a mode plus the parameters that mode reads.  The anchored modes
# schedule the change per seed at a fraction of the action distance from the
# reset pose to the item the intervention removes, so it fires before any
# controller can have collected that item: the same intervention on the same
# step for every controller.  A global fixed step cannot do that — a fast
# controller collects the (nearest) planned item long before step 15 — and
# progress-conditioned timing fires at a different step per controller.  The
# legacy entries stay selectable by name for reproducing the earlier sweeps.
TIMING_CONFIGS: Dict[str, Dict[str, Any]] = {
    "anchored_early": {"mode": "anchored", "anchor_fraction": 0.25},
    "anchored_mid": {"mode": "anchored", "anchor_fraction": 0.5},
    "anchored_late": {"mode": "anchored", "anchor_fraction": 0.75},
    "anchored_random": {"mode": "anchored_random", "anchor_window": (0.25, 0.75)},
    "progress_conditioned": {"mode": "progress_conditioned"},
    "fixed_early": {"mode": "fixed", "step": 15},
    "fixed_mid": {"mode": "fixed", "step": 25},
    "fixed_late": {"mode": "fixed", "step": 35},
    "random": {"mode": "random", "step_range": (10, 35)},
}

DEFAULT_TIMING_MODES = [
    "anchored_early", "anchored_mid", "anchored_late", "anchored_random",
    "progress_conditioned",
]

# Conditions from these keys keep their historical directory names so old
# result trees stay readable; the new ones are named by their timing key.
LEGACY_TIMING_KEYS = frozenset({"fixed_early", "fixed_mid", "fixed_late", "random"})


def main():
    parser = argparse.ArgumentParser(description="Run full scientific sweep across seeds, timing, and severities.")
    parser.add_argument("--dqn_checkpoint", required=True)
    parser.add_argument("--meta_checkpoint", required=True)
    parser.add_argument("--learned_checkpoint", required=True)
    parser.add_argument("--num_episodes", type=int, default=100, help="Episodes per condition")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--severities", nargs="+", default=["conflicting", "compatible", "decoy"])
    parser.add_argument(
        "--timing_modes", nargs="+", default=list(DEFAULT_TIMING_MODES),
        choices=sorted(TIMING_CONFIGS),
        help="Timing regimes to run. The anchored ones fire at a fraction of "
             "the action distance to the item the change removes, so every "
             "controller meets the same intervention on the same step; the "
             "legacy fixed_*/random entries stay selectable by name.",
    )
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help="Key placement passed to every benchmark run.",
    )
    parser.add_argument(
        "--num_keys", type=int, default=None,
        help="Passed through to the benchmark; defaults to the primitive DQN "
             "checkpoint's own palette size.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--include_bfs", action="store_true", default=False, help="Include BFS Action Oracle ceiling")
    parser.add_argument("--mismatch_type", nargs="+", default=sorted(DETECTOR_CLASSES),
                        choices=sorted(DETECTOR_CLASSES),
                        help="Detectors feeding the threshold strategies; one "
                             "mismatch_threshold_<detector>_<tau> strategy per pair.")
    parser.add_argument("--mismatch_thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7],
                        help="Tau grid for mismatch_threshold strategies and detection stats.")
    parser.add_argument("--parallel", type=int, default=1,
                        help="Number of conditions to run concurrently in a process pool.")
    parser.add_argument("--variants", default=None,
                        help="JSON list of {label, meta_checkpoint, learned_checkpoint}; "
                             "every condition is repeated once per entry.")
    parser.add_argument("--single_thread", dest="single_thread", action="store_true", default=True,
                        help="Pin each worker to one BLAS/torch thread (default).")
    parser.add_argument("--no_single_thread", dest="single_thread", action="store_false")
    parser.add_argument("--output_dir", default="results/scientific_sweep")
    args = parser.parse_args()

    if args.parallel < 1:
        parser.error("--parallel must be >= 1")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("WARNING: CUDA was requested but torch.cuda.is_available() is False. Falling back to CPU.", file=sys.stderr)
        args.device = "cpu"
    elif args.device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        print("WARNING: MPS was requested but is not available. Falling back to CPU.", file=sys.stderr)
        args.device = "cpu"

    repo_root = str(Path(__file__).resolve().parent.parent)
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    def _resolve_checkpoint(p: str, name: str) -> str:
        path = Path(p)
        if path.is_file():
            return str(path.resolve())
        alt = Path(repo_root) / p
        if alt.is_file():
            return str(alt.resolve())
        parts = path.parts
        if len(parts) > 1:
            alt2 = Path(repo_root).joinpath(*parts[1:])
            if alt2.is_file():
                return str(alt2.resolve())
        raise FileNotFoundError(
            f"{name} not found at '{p}'. Checked:\n"
            f"  - {path.resolve()}\n"
            f"  - {alt.resolve()}"
        )

    dqn_checkpoint = _resolve_checkpoint(args.dqn_checkpoint, "--dqn_checkpoint")

    variants = load_variants(args.variants)
    labelled = bool(variants)
    if not variants:
        variants = [Variant(
            label="default",
            meta_checkpoint=_resolve_checkpoint(args.meta_checkpoint, "--meta_checkpoint"),
            learned_checkpoint=_resolve_checkpoint(args.learned_checkpoint, "--learned_checkpoint"),
            labelled=False,
        )]
    else:
        resolved_variants = []
        for v in variants:
            resolved_variants.append(Variant(
                label=v.label,
                meta_checkpoint=_resolve_checkpoint(v.meta_checkpoint, f"variant {v.label} meta_checkpoint"),
                learned_checkpoint=_resolve_checkpoint(v.learned_checkpoint, f"variant {v.label} learned_checkpoint"),
                labelled=v.labelled,
            ))
        variants = resolved_variants

    specs: List[ConditionSpec] = []
    for variant in variants:
        for severity in args.severities:
            for t_key in args.timing_modes:
                if t_key not in TIMING_CONFIGS:
                    continue
                timing = TIMING_CONFIGS[t_key]
                specs.append(ConditionSpec(
                    variant=variant,
                    severity=severity,
                    timing_key=t_key,
                    mode=timing["mode"],
                    step=timing.get("step", 35),
                    step_range=tuple(timing.get("step_range", (10, 60))),
                    anchor_fraction=timing.get("anchor_fraction", 0.5),
                    anchor_window=tuple(timing.get("anchor_window", (0.25, 0.75))),
                    dqn_checkpoint=dqn_checkpoint,
                    num_episodes=args.num_episodes,
                    seed=args.seed,
                    device=args.device,
                    include_bfs=args.include_bfs,
                    mismatch_types=tuple(args.mismatch_type),
                    mismatch_thresholds=tuple(args.mismatch_thresholds),
                    single_thread=args.single_thread,
                    repo_root=repo_root,
                    key_placement=args.key_placement,
                    num_keys=args.num_keys,
                ))

    print(
        f">>> {len(specs)} conditions "
        f"({len(variants)} variant(s) x {len(args.severities)} severities x "
        f"{len(args.timing_modes)} timing modes), --parallel {args.parallel}"
    )
    sweep_started = time.time()
    records: List[Dict[str, Any]] = []
    if args.parallel == 1:
        for idx, spec in enumerate(specs, start=1):
            print(f"\n>>> [{idx}/{len(specs)}] {spec.name}")
            rec = run_single_condition(spec, out_root)
            records.append(rec)
            status = "FAILED" if rec["error"] else "ok"
            print(f"<<< [{idx}/{len(specs)}] {spec.name} {status} ({rec['wall_seconds']}s)")
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.parallel) as pool:
            futures = {pool.submit(run_single_condition, spec, out_root): spec for spec in specs}
            done = 0
            for future in concurrent.futures.as_completed(futures):
                spec = futures[future]
                done += 1
                try:
                    rec = future.result()
                except Exception as exc:
                    rec = {
                        "variant": spec.variant.label,
                        "severity": spec.severity,
                        "timing_key": spec.timing_key,
                        "cond_dir": str(spec.cond_dir(out_root)),
                        "json_path": None,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                        "wall_seconds": None,
                    }
                records.append(rec)
                status = "FAILED" if rec["error"] else "ok"
                print(
                    f"<<< [{done}/{len(specs)}] {spec.name} {status} "
                    f"({rec.get('wall_seconds')}s)"
                )
    sweep_wall = time.time() - sweep_started
    print(f"\n>>> All conditions finished in {sweep_wall:.1f}s wall clock.")

    # Aggregate. A failed condition is recorded and skipped, never fatal.
    by_label: Dict[str, Dict[str, Dict[str, Any]]] = {v.label: {} for v in variants}
    step_logs_by_label: Dict[str, Dict[str, List[Path]]] = {v.label: {} for v in variants}
    errors: List[Dict[str, Any]] = []
    by_key = {(r["variant"], r["severity"], r["timing_key"]): r for r in records}

    for spec in specs:
        rec = by_key.get((spec.variant.label, spec.severity, spec.timing_key))
        if rec is None or rec.get("error"):
            errors.append({
                "variant": spec.variant.label,
                "severity": spec.severity,
                "timing_key": spec.timing_key,
                "error": (rec or {}).get("error", "condition did not run"),
            })
            continue
        try:
            with open(rec["json_path"], "r") as fp:
                data = json.load(fp)
            payload = aggregate_condition(data)
        except Exception as exc:
            errors.append({
                "variant": spec.variant.label,
                "severity": spec.severity,
                "timing_key": spec.timing_key,
                "error": f"aggregation failed: {type(exc).__name__}: {exc}",
            })
            continue
        payload["condition_dir"] = rec["cond_dir"]
        payload["wall_seconds"] = rec.get("wall_seconds")
        by_label[spec.variant.label].setdefault(spec.severity, {})[spec.timing_key] = payload
        step_logs_by_label[spec.variant.label].setdefault(spec.timing_key, []).append(
            Path(rec["cond_dir"]) / "detector_steps.jsonl"
        )

    # Pooled detector ROC/PR per timing mode (positives come from the
    # conflicting conditions, negatives from the compatible/decoy ones).
    pooled_by_label: Dict[str, Dict[str, Any]] = {}
    for variant in variants:
        pooled_by_label[variant.label] = _pool_detector_roc(
            step_logs_by_label[variant.label],
            variant.output_root(out_root),
            args.severities,
        )

    if labelled:
        all_results: Dict[str, Any] = {}
        for variant in variants:
            entry = dict(by_label[variant.label])
            entry["_pooled_detector_roc"] = pooled_by_label[variant.label]
            entry["_checkpoints"] = {
                "meta_checkpoint": variant.meta_checkpoint,
                "learned_checkpoint": variant.learned_checkpoint,
            }
            all_results[variant.label] = entry
    else:
        label = variants[0].label
        all_results = dict(by_label[label])
        all_results["_pooled_detector_roc"] = pooled_by_label[label]
    all_results["_condition_errors"] = errors
    all_results["_wall_seconds"] = round(sweep_wall, 1)
    all_results["_parallel"] = args.parallel
    checkpoint_paths: Dict[str, Optional[str]] = {
        "primitive": args.dqn_checkpoint,
    }
    for variant in variants:
        checkpoint_paths[f"meta_policy:{variant.label}"] = variant.meta_checkpoint
        checkpoint_paths[f"learned_termination:{variant.label}"] = variant.learned_checkpoint
    all_results["_provenance"] = build_run_provenance(
        repo_root=repo_root,
        config=vars(args),
        checkpoints=checkpoint_paths,
        device=args.device,
    )

    sweep_summary_path = out_root / "scientific_sweep_summary.json"
    with open(sweep_summary_path, "w") as fp:
        json.dump(all_results, fp, indent=2)

    markdown = build_markdown_summary(
        by_label, pooled_by_label, errors, labelled, list(args.severities)
    )
    markdown_path = out_root / "scientific_sweep_summary.md"
    with open(markdown_path, "w") as fp:
        fp.write(markdown)

    print("\n" + markdown)
    print(f"\n{'=' * 95}")
    if errors:
        print(f"SCIENTIFIC SWEEP COMPLETED WITH {len(errors)} FAILED CONDITION(S).")
        for err in errors:
            print(f"  - {err['variant']}/{err['severity']}/{err['timing_key']}: {err['error']}")
    else:
        print(f"CONSOLIDATED SCIENTIFIC SWEEP COMPLETED SUCCESSFULLY!")
    print(f"Wall clock: {sweep_wall:.1f}s across {len(specs)} conditions (--parallel {args.parallel})")
    print(f"Summary JSON saved to: {sweep_summary_path}")
    print(f"Markdown summary saved to: {markdown_path}")
    print(f"{'=' * 95}\n")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
