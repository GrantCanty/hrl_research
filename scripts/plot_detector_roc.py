#!/usr/bin/env python3
"""
ROC / precision-recall analysis of the four mismatch detectors M(s, o, g).

This is Student 1's deliverable to Student 2 (proposal §9.1, §9.3): a
threshold-independent characterisation of every detector, from which
``MismatchThresholdTermination``'s operating point tau is chosen.

All four detectors are evaluated on the *same* seeded episodes, so the curves
differ only in the signal, never in the trajectory.  Both tracks are supported:

single-goal (default)
    ``DynamicGoalEnv`` with scripted BFS options and ``goal_reached``
    termination, so the option keeps pursuing the superseded goal after t* and
    the post-change mismatch is actually observable.

multi-item (``--multi_item``)
    ``MultiItemEnv`` driven by the trained SMDP meta-policy and DQN options,
    reusing ``compare_multi_item_agents.run_hrl_episode`` so the labelling
    matches what the scientific sweep emits.

Ground truth (see ``hrl_termination.logging.roc``): a step is positive when it
follows a change while the running option's target no longer serves the
objective that actually earns reward, and negative otherwise — before any
change, inside a decoy window (which moves only the announcement), and after
the option has been re-pointed at a valid target.  The severity name is
recorded but does not define the label.

Two statistical units are reported: step level (steps are correlated within an
episode and long episodes dominate) and change-event level (one primary
observation per event, scored at the first observable post-change state).
Window maxima are retained only as latency diagnostics. Both units carry an
episode-clustered bootstrap CI for the AUROC.

Usage:
    python scripts/plot_detector_roc.py --num_episodes 40 --output_dir results/detector_roc

    python scripts/plot_detector_roc.py --multi_item \
      --dqn_checkpoint checkpoints/primitive_dqns/<primitive>.pt \
      --meta_checkpoint checkpoints/meta_policy/meta_policy_dqn.best.pt \
      --num_episodes 20 --output_dir results/detector_roc_multi
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from hrl_termination.envs.dynamic_goal_env import (
    GOAL_COLORS,
    KEY_PLACEMENTS,
    DynamicGoalEnv,
)
from hrl_termination.envs.goal_change_generator import (
    ChangeFrequency,
    ChangeSeverity,
    TriggerMode,
)
from hrl_termination.logging.plotting import (
    plot_detection_delay_distribution,
    plot_detection_delay_vs_far,
    plot_pr_curves,
    plot_roc_curves,
)
from hrl_termination.logging.roc import (
    AUPRC_DEFINITION,
    aggregate_event_scores,
    compute_detector_curves,
    curves_to_dict,
    option_invalidation_flags,
    step_and_event_level_roc,
    summarize_auc,
)
from hrl_termination.options.navigate_to import NavigateToOption
from hrl_termination.options.meta_policy import GreedyMetaPolicy

from compare_multi_item_agents import make_detectors  # noqa: E402

SEVERITIES = ("conflicting", "compatible", "decoy")


def collect_single_goal_records(
    detectors: Dict[str, object],
    severity: str,
    num_episodes: int,
    seed: int,
    grid_size: int,
    num_keys: int,
    layout: str,
    key_placement: str,
    max_steps: int,
    goal_change_step: int,
    decoy_duration: int,
    goal_change_mode: str = "progress_conditioned",
    goal_change_range: Tuple[int, int] = (10, 35),
    progress_threshold: float = 0.5,
    anchor_fraction: float = 0.5,
    anchor_window: Tuple[float, float] = (0.25, 0.75),
) -> List[dict]:
    """Run seeded DynamicGoalEnv episodes and log per-step detector scores.

    The option is *never* re-selected after the change (``goal_reached``
    semantics), which is what makes the post-change steps genuine positives.
    """
    trigger = {
        "fixed": TriggerMode.FIXED_STEP,
        "random": TriggerMode.UNIFORM_RANDOM,
        "progress_conditioned": TriggerMode.PROGRESS_CONDITIONED,
        "anchored": TriggerMode.ANCHORED,
        "anchored_random": TriggerMode.ANCHORED_RANDOM,
    }[goal_change_mode]
    goal_change_config = {
        "mode": trigger,
        "severity": ChangeSeverity(severity),
        "frequency": ChangeFrequency.SINGLE,
        "fixed_change_step": goal_change_step,
        "random_window": tuple(goal_change_range),
        "progress_threshold": progress_threshold,
        "anchor_fraction": anchor_fraction,
        "anchor_window": tuple(anchor_window),
        "decoy_duration": decoy_duration,
        "selection_reference": "initial_agent",
        "max_switches": 1,
    }

    records: List[dict] = []
    meta_policy = GreedyMetaPolicy()

    for ep in range(num_episodes):
        ep_seed = seed + ep
        env = DynamicGoalEnv(
            grid_size=grid_size,
            num_keys=num_keys,
            layout=layout,
            key_placement=key_placement,
            max_steps=max_steps,
            goal_change_config=goal_change_config,
            seed=ep_seed,
        )
        try:
            obs, info = env.reset(seed=ep_seed)
            state = env.get_grid_state()
            options = {c: NavigateToOption(target_color=c) for c in env.goal_colors}
            active_option = meta_policy.select_option(
                state, info["current_goal"], options
            )

            change_step = None
            change_severity = None
            change_is_decoy = False
            change_detour = None
            event_index = None
            done = False
            while not done:
                state = env.get_grid_state()
                if active_option.termination(state) >= 1.0:
                    break

                after_change = change_step is not None
                invalidated_true, invalidated_announced = option_invalidation_flags(
                    active_option.target_goal, state, env
                )
                scores = {
                    name: float(det.compute(state, active_option, env.current_goal))
                    for name, det in detectors.items()
                }
                records.append({
                    "episode": f"{severity}/{ep_seed}",
                    "step": env.step_count,
                    "severity": change_severity if after_change else None,
                    "is_decoy": change_is_decoy if after_change else None,
                    "detour": change_detour if after_change else None,
                    "after_change": after_change,
                    "event_index": event_index if after_change else None,
                    "option_is_obsolete": active_option.target_goal != env.current_goal,
                    "option_invalidated_true": invalidated_true,
                    "option_invalidated_announced": invalidated_announced,
                    "scores": scores,
                })

                action = active_option.policy(state)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                event = info.get("goal_change_event")
                if event is not None and change_step is None:
                    change_step = env.step_count
                    change_severity = event.severity.value
                    change_is_decoy = bool(event.is_decoy)
                    change_detour = getattr(event, "detour", None)
                    event_index = 0
        finally:
            env.close()

    return records


def collect_multi_item_records(
    detectors: Dict[str, object],
    severity: str,
    num_episodes: int,
    seed: int,
    args: argparse.Namespace,
) -> List[dict]:
    """Run seeded MultiItemEnv episodes with the trained meta-policy."""
    from hrl_termination.agents.goal_conditioned_dqn import (
        GoalConditionedDQN,
        checkpoint_goal_colors,
    )
    from hrl_termination.envs.multi_item_env import MultiItemEnv
    from hrl_termination.options.meta_policy import SMDPMetaPolicyDQN
    from hrl_termination.options.rl_navigate_to import RLNavigateToOption
    from hrl_termination.termination.goal_reached import GoalReachedTermination

    from compare_multi_item_agents import run_hrl_episode

    primitive_agent = GoalConditionedDQN.load(args.dqn_checkpoint, device=args.device)
    primitive_agent.eval_mode = True
    goal_colors = checkpoint_goal_colors(primitive_agent, args.num_keys)
    options_dict = {c: RLNavigateToOption(c, primitive_agent) for c in goal_colors}

    meta_policy = SMDPMetaPolicyDQN(
        goal_colors=goal_colors, grid_size=args.grid_size, device=args.device
    )
    if args.meta_checkpoint:
        meta_policy.load(args.meta_checkpoint)

    goal_change_config = {
        "change_step_mode": args.goal_change_mode,
        "fixed_change_step": args.goal_change_step,
        "change_step_range": tuple(args.goal_change_range),
        "progress_threshold": args.progress_threshold,
        "anchor_fraction": args.anchor_fraction,
        "anchor_window": tuple(args.anchor_window),
        "severity": severity,
        "decoy_duration": args.decoy_duration,
    }

    strategy = GoalReachedTermination()
    records: List[dict] = []
    for ep in range(num_episodes):
        env = MultiItemEnv(
            grid_size=args.grid_size,
            layout=args.layout,
            num_keys=len(goal_colors),
            key_placement=args.key_placement,
            order_length=args.order_length,
            max_steps=args.max_steps,
            goal_change_config=goal_change_config,
            seed=seed + ep,
        )
        outcome = run_hrl_episode(
            env=env,
            meta_policy=meta_policy,
            options_dict=options_dict,
            termination_strategy=strategy,
            max_steps=args.max_steps,
            goal_colors=goal_colors,
            signal_detector=detectors["goal_identity"],
            diagnostic_detectors=detectors,
            taus=(0.5,),
            collect_step_records=True,
            episode_id=f"{severity}/{seed + ep}",
        )
        records.extend(outcome["step_records"])
    return records


def compute_detection_and_delay_metrics(
    all_records: List[dict],
    detectors: List[str],
    threshold: float = 0.5,
) -> Tuple[Dict[str, dict], Dict[str, List[int]]]:
    """
    Compute Student 1 detection metrics for each mismatch detector:
    - Detection delay (steps after change t* until score >= threshold)
    - Wasted steps (steps under obsolete option after t*)
    - Detection rate (% of conflicting changes detected)
    - Decoy / compatible False Positive Rate (% of non-conflicting episodes with false trigger)
    """
    from collections import defaultdict
    import numpy as np

    # Group records by episode
    records_by_ep: Dict[str, List[dict]] = defaultdict(list)
    for r in all_records:
        records_by_ep[r["episode"]].append(r)

    delays_by_detector: Dict[str, List[int]] = {d: [] for d in detectors}
    wasted_by_detector: Dict[str, List[int]] = {d: [] for d in detectors}
    detected_count: Dict[str, int] = {d: 0 for d in detectors}
    false_positives: Dict[str, int] = {d: 0 for d in detectors}
    num_conflicting = 0
    num_non_conflicting = 0

    for ep_id, ep_records in records_by_ep.items():
        ep_records.sort(key=lambda x: x["step"])
        change_step = None
        change_idx = None
        for i, r in enumerate(ep_records):
            if r.get("after_change"):
                change_step = r["step"]
                change_idx = i
                break

        if change_step is None:
            continue

        # Check whether the change caused option obsolescence
        first_change_r = ep_records[change_idx]
        is_conflicting = (
            first_change_r.get("severity") == "conflicting"
            or any(
                bool(r.get("option_invalidated_true") or r.get("option_is_obsolete"))
                for r in ep_records[change_idx:]
            )
        )
        if first_change_r.get("is_decoy") or first_change_r.get("severity") in ("decoy", "compatible"):
            is_conflicting = False

        if is_conflicting:
            num_conflicting += 1
            max_wasted_for_ep = ep_records[-1]["step"] - change_step
            for d in detectors:
                detected_step = None
                for r in ep_records[change_idx:]:
                    score = r.get("scores", {}).get(d)
                    if score is not None and float(score) >= threshold:
                        detected_step = r["step"]
                        break
                if detected_step is not None:
                    delay = max(0, detected_step - change_step)
                    delays_by_detector[d].append(delay)
                    wasted_by_detector[d].append(delay)
                    detected_count[d] += 1
                else:
                    wasted_by_detector[d].append(max_wasted_for_ep)
        else:
            num_non_conflicting += 1
            for d in detectors:
                has_fp = False
                for r in ep_records[change_idx:]:
                    score = r.get("scores", {}).get(d)
                    if score is not None and float(score) >= threshold:
                        has_fp = True
                        break
                if has_fp:
                    false_positives[d] += 1

    summary: Dict[str, dict] = {}
    for d in detectors:
        delays = delays_by_detector[d]
        wasted = wasted_by_detector[d]
        summary[d] = {
            "threshold": threshold,
            "num_conflicting": num_conflicting,
            "num_detected": detected_count[d],
            "detection_rate": (detected_count[d] / num_conflicting) if num_conflicting > 0 else 0.0,
            "detection_delay_mean": float(np.mean(delays)) if delays else None,
            "detection_delay_std": float(np.std(delays)) if len(delays) > 1 else (0.0 if delays else None),
            "detection_delay_median": float(np.median(delays)) if delays else None,
            "wasted_steps_mean": float(np.mean(wasted)) if wasted else None,
            "wasted_steps_std": float(np.std(wasted)) if len(wasted) > 1 else (0.0 if wasted else None),
            "num_non_conflicting": num_non_conflicting,
            "false_positive_count": false_positives[d],
            "false_positive_rate": (false_positives[d] / num_non_conflicting) if num_non_conflicting > 0 else 0.0,
        }

    return summary, delays_by_detector


def compute_delay_vs_far_frontier(
    all_records: List[dict],
    detectors: List[str],
    taus: Sequence[float] = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
) -> Dict[str, Dict[str, List[float]]]:
    """
    Compute Detection Delay vs False Alarm Rate across a threshold spectrum tau.
    """
    frontier: Dict[str, Dict[str, List[float]]] = {
        d: {"far": [], "delay": [], "tau": []} for d in detectors
    }
    for tau in taus:
        summary, _ = compute_detection_and_delay_metrics(
            all_records, detectors=detectors, threshold=tau
        )
        for d in detectors:
            far = summary[d]["false_positive_rate"]
            delay = summary[d]["detection_delay_mean"]
            if delay is not None and not np.isnan(delay):
                frontier[d]["far"].append(float(far))
                frontier[d]["delay"].append(float(delay))
                frontier[d]["tau"].append(float(tau))
    return frontier


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ROC / PR curves for the four mismatch detectors."
    )
    parser.add_argument("--multi_item", action="store_true",
                        help="Use the multi-item track instead of the single-goal one.")
    parser.add_argument("--num_episodes", type=int, default=40,
                        help="Episodes per severity.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--severities", nargs="+", default=list(SEVERITIES))
    parser.add_argument("--output_dir", default="results/detector_roc")
    parser.add_argument("--bootstraps", type=int, default=500,
                        help="Episode-clustered bootstrap resamples for the AUROC CI.")

    # Environment (defaults differ per track; multi-item overrides below)
    parser.add_argument("--grid_size", type=int, default=None)
    parser.add_argument(
        "--num_keys", type=int, default=None,
        help="Defaults to the whole palette, or to the primitive DQN "
             "checkpoint's palette size under --multi_item.",
    )
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help="'uniform' scatters the keys over free interior cells; 'rooms' "
             "reproduces the old one-key-per-room layout (max 4 keys).",
    )
    parser.add_argument("--layout", default=None, choices=[None, "open", "four_rooms"])
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--goal_change_mode",
                        choices=["fixed", "random", "progress_conditioned",
                                 "anchored", "anchored_random"],
                        default="progress_conditioned",
                        help="When the change fires; mirrors the benchmark. progress_conditioned fires "
                             "in nearly every episode, a fixed step only in those still running.")
    parser.add_argument("--goal_change_step", type=int, default=10, help="Step for --goal_change_mode fixed.")
    parser.add_argument("--goal_change_range", type=int, nargs=2, default=[10, 35],
                        help="Window for --goal_change_mode random.")
    parser.add_argument("--progress_threshold", type=float, default=0.5,
                        help="Progress fraction for --goal_change_mode progress_conditioned.")
    parser.add_argument("--anchor_fraction", type=float, default=0.5,
                        help="Fraction of the reset action distance to the "
                             "target item at which an anchored change fires.")
    parser.add_argument("--anchor_window", type=float, nargs=2, default=[0.25, 0.75],
                        help="Fraction window for --goal_change_mode anchored_random.")
    parser.add_argument("--decoy_duration", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Operating threshold tau for detection delay, wasted steps, and FPR.")
    parser.add_argument("--order_length", type=int, default=3)

    # Multi-item checkpoints
    parser.add_argument("--dqn_checkpoint", default=None)
    parser.add_argument("--meta_checkpoint", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.multi_item:
        if not args.dqn_checkpoint:
            raise SystemExit("--multi_item requires --dqn_checkpoint (and normally --meta_checkpoint)")
        args.grid_size = args.grid_size or 13
        args.layout = args.layout or "four_rooms"
        args.max_steps = args.max_steps or 250
    else:
        args.grid_size = args.grid_size or 8
        args.layout = args.layout or "open"
        args.max_steps = args.max_steps or 100
        args.num_keys = args.num_keys or len(GOAL_COLORS)

    detectors = make_detectors()
    all_records: List[dict] = []
    per_severity_counts: Dict[str, int] = {}

    for severity in args.severities:
        print(f"Collecting {args.num_episodes} episodes at severity={severity} ...")
        if args.multi_item:
            recs = collect_multi_item_records(
                detectors, severity, args.num_episodes, args.seed, args
            )
        else:
            recs = collect_single_goal_records(
                detectors,
                severity=severity,
                num_episodes=args.num_episodes,
                seed=args.seed,
                grid_size=args.grid_size,
                num_keys=args.num_keys,
                layout=args.layout,
                key_placement=args.key_placement,
                max_steps=args.max_steps,
                goal_change_step=args.goal_change_step,
                decoy_duration=args.decoy_duration,
                goal_change_mode=args.goal_change_mode,
                goal_change_range=tuple(args.goal_change_range),
                progress_threshold=args.progress_threshold,
                anchor_fraction=args.anchor_fraction,
                anchor_window=tuple(args.anchor_window),
            )
        per_severity_counts[severity] = len(recs)
        all_records.extend(recs)

    detector_names = sorted(detectors)
    both = step_and_event_level_roc(
        all_records,
        detectors=detector_names,
        bootstrap_resamples=args.bootstraps,
        bootstrap_seed=args.seed,
    )
    event_records = aggregate_event_scores(all_records, detectors=detector_names)
    curves = compute_detector_curves(event_records, detectors=detector_names)
    detection_summary, delays_by_detector = compute_detection_and_delay_metrics(
        all_records, detectors=detector_names, threshold=args.threshold
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    track = "multi-item" if args.multi_item else "single-goal"
    plot_roc_curves(curves, str(out_dir / "roc_curves.png"),
                    title=f"Event-Onset Mismatch Detector ROC ({track})")
    plot_pr_curves(curves, str(out_dir / "pr_curves.png"),
                   title=f"Event-Onset Mismatch Detector Precision-Recall ({track})")
    plot_detection_delay_distribution(delays_by_detector, str(out_dir / "detection_delay_dist.png"))
    delay_far_data = compute_delay_vs_far_frontier(all_records, detectors=detector_names)
    plot_detection_delay_vs_far(delay_far_data, str(out_dir / "detection_delay_vs_far.png"))

    payload = {
        "track": track,
        "num_episodes_per_severity": args.num_episodes,
        "severities": args.severities,
        "steps_per_severity": per_severity_counts,
        "total_steps": len(all_records),
        "label_rule": (
            "positive = post-change step whose running option no longer serves "
            "the true objective; the severity name does not define the label"
        ),
        "auprc_definition": AUPRC_DEFINITION,
        "primary_unit": "change_event",
        "event_score_rule": "first_observable_post_change_step",
        "auc": summarize_auc(curves),
        "curves": curves_to_dict(curves),
        "by_statistical_unit": both,
        "student_1_detection_metrics": detection_summary,
        "delay_vs_far_frontier": delay_far_data,
    }
    with open(out_dir / "roc_data.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    n_events = both["event_level"]["num_observations"]
    print(
        f"\nDetector summary ({track}, {len(all_records)} steps, "
        f"{n_events} change events). CIs are episode-clustered bootstraps "
        f"({args.bootstraps} resamples) of the rank AUROC."
    )
    header = (
        f"{'Detector':<16} | {'Unit':<6} | {'AUROC':<8} | {'95% CI':<18} | "
        f"{'AUPRC':<8} | {'AP':<8} | {'#pos':<6} | {'#neg':<6}"
    )
    print(header)
    print("-" * len(header))
    for name in detector_names:
        for unit_key, unit_label in (("step_level", "step"), ("event_level", "event")):
            auc = both[unit_key]["auc"][name]
            rank = auc.get("auroc_rank")
            ci = auc.get("auroc_ci") or {}
            ci_text = (
                "n/a" if ci.get("ci_lower") is None
                else f"[{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}]"
            )
            rank_text = "n/a" if rank is None else f"{rank:.3f}"

            def number(value: object) -> str:
                # A detector with no observations at this unit has no curve.
                return "n/a" if value is None else f"{float(value):.3f}"

            print(
                f"{name:<16} | {unit_label:<6} | {rank_text:<8} | {ci_text:<18} | "
                f"{number(auc['auprc']):<8} | {number(auc['average_precision']):<8} | "
                f"{auc['num_positive']:<6} | {auc['num_negative']:<6}"
            )
    print(f"\nAUPRC definition: {AUPRC_DEFINITION}")

    print(f"\nStudent 1 Detection Delay & Stability Summary (Threshold τ = {args.threshold}):")
    det_header = (
        f"{'Detector':<16} | {'Det Rate':<9} | {'Mean Delay ± SD':<18} | "
        f"{'Median Delay':<13} | {'Mean Wasted ± SD':<18} | {'Decoy FPR':<9}"
    )
    print(det_header)
    print("-" * len(det_header))
    for name in detector_names:
        m = detection_summary[name]
        d_rate = f"{m['detection_rate']*100:.1f}%"
        if m['detection_delay_mean'] is not None:
            delay_str = f"{m['detection_delay_mean']:.2f} ± {m['detection_delay_std']:.2f}"
            med_delay = f"{m['detection_delay_median']:.1f}"
        else:
            delay_str = "n/a"
            med_delay = "n/a"
        if m['wasted_steps_mean'] is not None:
            wasted_str = f"{m['wasted_steps_mean']:.2f} ± {m['wasted_steps_std']:.2f}"
        else:
            wasted_str = "n/a"
        fpr_str = f"{m['false_positive_rate']*100:.1f}%"
        print(
            f"{name:<16} | {d_rate:<9} | {delay_str:<18} | "
            f"{med_delay:<13} | {wasted_str:<18} | {fpr_str:<9}"
        )

    print(
        f"\nWrote roc_curves.png, pr_curves.png, detection_delay_dist.png "
        f"and roc_data.json to {out_dir}"
    )


if __name__ == "__main__":
    main()
