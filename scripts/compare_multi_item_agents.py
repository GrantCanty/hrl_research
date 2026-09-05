#!/usr/bin/env python3
"""
Master Comparison Benchmark: Flat RL vs HRL Across Option Termination Strategies
on Multi-Item Sequential Order Fulfillment.

Features:
- Paired episode seeds across all agents
- Flexible goal change timing (fixed step, uniform random interval, progress-conditioned)
- Comprehensive distributional diagnostics: Mean ± Std, Median (P50), P95, P99, Timeout Rate
- Deliberation cost sensitivity evaluation (zeta in [0, 5])
- Chattering and switching dynamics
- Optional watchdog timeout ablation for learned termination
- Optional BFS Action Oracle ceiling baseline (--include_bfs), with per-episode regret
- Detection (Student 1) vs decision (Student 2) false-positive accounting, plus
  detector ROC/PR curves over the tau grid

Objective semantics
-------------------
``MultiItemEnv``'s order is an **unordered set**: picking up *any* colour in
``unfulfilled_order`` fulfils part of the order.  The "current external goal"
handed to the termination strategies is therefore the option's own target when
that target is still outstanding, and otherwise the nearest outstanding item.
Treating ``unfulfilled_order[0]`` as the goal (as this script previously did)
made ``immediate`` / ``value_based`` / ``deliberation_cost`` see target != goal
on every step whenever the meta-policy legitimately picked a different
outstanding item, inflating their switch counts.

Switching frequency here counts **strategy-triggered** terminations only:
natural option completion breaks out of the inner loop before the strategy is
consulted, so it is never counted as a switch.

Usage:
    python scripts/compare_multi_item_agents.py \
      --dqn_checkpoint checkpoints/primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt \
      --meta_checkpoint checkpoints/meta_policy/meta_policy_dqn.best.pt \
      --learned_checkpoint checkpoints/learned_termination/learned_termination_last_meta.best.pt \
      --num_episodes 500 \
      --change_severity conflicting \
      --goal_change_mode random \
      --goal_change_range 10 60 \
      --mismatch_type goal_identity \
      --mismatch_thresholds 0.3 0.5 0.7 \
      --include_bfs \
      --output_dir results/multi_item_benchmark/conflicting
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
from hrl_termination.agents.shaping import ActionDistanceOracle
from hrl_termination.envs.multi_item_env import MultiItemEnv
from hrl_termination.logging.roc import (
    compute_detector_curves,
    curves_to_dict,
    summarize_auc,
)
from hrl_termination.mismatch.geometric import GeometricMismatch
from hrl_termination.mismatch.goal_identity import GoalIdentityMismatch
from hrl_termination.mismatch.multi_item import UNREACHABLE, nearest_item
from hrl_termination.mismatch.predictive import PredictiveMismatch
from hrl_termination.mismatch.value_based import ValueBasedMismatch
from hrl_termination.options.meta_policy import SMDPMetaPolicyDQN
from hrl_termination.options.rl_navigate_to import RLNavigateToOption
from hrl_termination.termination.fixed_duration import FixedDurationTermination
from hrl_termination.termination.goal_reached import GoalReachedTermination
from hrl_termination.termination.immediate import ImmediateTermination
from hrl_termination.termination.mismatch_threshold import MismatchThresholdTermination
from hrl_termination.termination.value_based import ValueBasedTermination
from hrl_termination.termination.deliberation_cost import DeliberationCostTermination
from hrl_termination.termination.learned import LearnedTermination


DETECTOR_CLASSES = {
    "goal_identity": GoalIdentityMismatch,
    "geometric": GeometricMismatch,
    "value_based": ValueBasedMismatch,
    "predictive": PredictiveMismatch,
}


def make_detectors() -> Dict[str, object]:
    """Instantiate all four mismatch detectors (they are stateless)."""
    return {name: cls() for name, cls in DETECTOR_CLASSES.items()}


def current_external_goal(state: dict, chosen_color: str) -> str:
    """Resolve the set-valued order into a single goal colour for beta(s, o, g).

    The order is unordered, so the option's own target is "the goal" whenever it
    is still outstanding; otherwise the objective is represented by the nearest
    outstanding item (BFS from the agent).  Falls back to the option's target
    when nothing outstanding is reachable.
    """
    unfulfilled = state.get("unfulfilled_order", [])
    if not unfulfilled:
        return chosen_color
    if chosen_color in unfulfilled:
        return chosen_color
    nearest, dist = nearest_item(
        state.get("agent_pos"), unfulfilled, state.get("key_positions", {}),
        state["walkable"],
    )
    if nearest is None or dist >= UNREACHABLE:
        return chosen_color
    return nearest


def bootstrap_mean_ci(
    data: List[float], num_bootstraps: int = 1000, ci: float = 0.95, seed: int = 42
) -> Dict[str, float]:
    """Non-parametric bootstrap CI for the mean."""
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
    rng = np.random.default_rng(seed)
    boot = rng.choice(arr, size=(num_bootstraps, arr.size), replace=True).mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": float(arr.mean()),
        "ci_lower": float(np.percentile(boot, alpha * 100)),
        "ci_upper": float(np.percentile(boot, (1.0 - alpha) * 100)),
    }


class WatchdogTerminationWrapper:
    """Wraps any termination strategy with a step-count safety watchdog."""
    def __init__(self, base_strategy, max_option_steps: int = 30):
        self.base = base_strategy
        self.max_option_steps = max_option_steps

    def reset(self):
        self.base.reset()

    def should_terminate(
        self,
        state: dict,
        active_option,
        current_goal: str,
        mismatch_signal: float,
        step_count: int,
        goal_changed: bool = False,
    ) -> bool:
        if step_count >= self.max_option_steps:
            return True
        return self.base.should_terminate(
            state=state,
            active_option=active_option,
            current_goal=current_goal,
            mismatch_signal=mismatch_signal,
            step_count=step_count,
            goal_changed=goal_changed,
        )


def _clairvoyant_order(env: MultiItemEnv) -> List[str]:
    """Outstanding items the *clairvoyant* oracle should pursue right now.

    ``MultiItemEnv`` pre-schedules a decoy's revert step and stashes the
    pre-decoy order in ``_decoy_original_order``.  A decoy announcement is
    therefore known in advance to be temporary, and an oracle that chased it
    would not be an upper bound on achievable behaviour, so during a decoy
    window the oracle keeps working the original order.
    """
    if getattr(env, "_decoy_revert_step", None) is not None:
        original = getattr(env, "_decoy_original_order", None)
        if original:
            collected = list(env.collected_items)
            return [c for c in original if c not in collected]
    return list(env.unfulfilled_order)


def run_bfs_oracle_episode(
    env: MultiItemEnv,
    max_steps: int,
) -> Tuple[bool, int, int, float]:
    """Run one matched episode for the BFS Action Oracle ceiling baseline.

    The oracle plans over primitive actions (position *and* heading, so turns
    are charged) and, because the order is a set, always heads for the *nearest*
    outstanding item rather than ``unfulfilled_order[0]``.  Decoy announcements
    are ignored (see :func:`_clairvoyant_order`).
    """
    obs, info = env.reset()
    state = env.get_grid_state()
    ep_steps = 0
    ep_reward = 0.0
    done = False
    oracles: Dict[str, ActionDistanceOracle] = {}

    while not done and ep_steps < max_steps:
        targets = _clairvoyant_order(env)
        if not targets:
            break

        # Nearest outstanding item by exact primitive-action distance.
        best_target, best_distance = None, None
        for color in targets:
            oracle = oracles.setdefault(color, ActionDistanceOracle(color))
            d = oracle.distance(state)
            if d is None:
                continue
            if best_distance is None or d < best_distance:
                best_target, best_distance = color, d
        if best_target is None:
            break

        acts = oracles[best_target].optimal_actions(state)
        action = acts[0] if acts else 3  # pickup if facing target
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        ep_steps += 1
        state = env.get_grid_state()
        done = terminated or truncated

    success = len(state.get("unfulfilled_order", [])) == 0
    items = len(state.get("collected_items", []))
    return success, ep_steps, items, ep_reward


def run_flat_rl_episode(
    env: MultiItemEnv,
    primitive_agent: GoalConditionedDQN,
    max_steps: int,
) -> Tuple[bool, int, int, float]:
    """Run one matched episode for Flat RL (1-step reactive)."""
    obs, info = env.reset()
    state = env.get_grid_state()
    ep_steps = 0
    ep_reward = 0.0
    done = False
    prev_action: int | None = None

    while not done and ep_steps < max_steps:
        unfulfilled = state.get("unfulfilled_order", [])
        if not unfulfilled:
            break
        # Flat reactive choice: directly act toward the current leading target
        current_target = unfulfilled[0]
        state["prev_action"] = prev_action
        action = primitive_agent.act(state, current_target)
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        prev_action = action
        ep_steps += 1
        state = env.get_grid_state()
        done = terminated or truncated

    success = len(state.get("unfulfilled_order", [])) == 0
    items = len(state.get("collected_items", []))
    return success, ep_steps, items, ep_reward


def run_hrl_episode(
    env: MultiItemEnv,
    meta_policy: SMDPMetaPolicyDQN,
    options_dict: dict,
    termination_strategy,
    max_steps: int,
    goal_colors: List[str],
    mismatch_detector,
    diagnostic_detectors: Optional[Dict[str, object]] = None,
    taus: Tuple[float, ...] = (0.3, 0.5, 0.7),
    collect_step_records: bool = False,
) -> dict:
    """Run one matched episode for HRL under a specified termination strategy.

    Parameters
    ----------
    mismatch_detector : MismatchDetector
        The detector whose score M(s, o, g) is fed to the termination strategy.
        (Previously this script hardcoded a binary goal-identity signal and
        never used the detector classes at all.)
    diagnostic_detectors : dict, optional
        Extra detectors evaluated at every step purely for the detection-delay /
        detection-false-positive / ROC statistics.  They never influence
        behaviour.
    taus : tuple of float
        Threshold grid at which detection is declared for the diagnostics.
    collect_step_records : bool
        Whether to keep step-level detector scores for ROC/PR analysis.

    Returns
    -------
    dict
        Episode outcome plus the detection/decision diagnostics.
    """
    obs, info = env.reset()
    state = env.get_grid_state()
    ep_steps = 0
    switches = 0
    natural_completions = 0
    switch_timestamps: List[int] = []
    ep_reward = 0.0
    done = False
    termination_strategy.reset()

    detectors = diagnostic_detectors or {}
    change_step: Optional[int] = None
    change_severity: Optional[str] = None
    # first_detection[detector][tau] = first step >= t* at which M > tau
    first_detection: Dict[str, Dict[float, Optional[int]]] = {
        name: {tau: None for tau in taus} for name in detectors
    }
    decision_step: Optional[int] = None
    step_records: List[dict] = []

    while not done and ep_steps < max_steps:
        # High-level Master Policy selects next sub-goal option
        opt_idx = meta_policy.select_option_index(state, eval_mode=True)
        chosen_color = goal_colors[opt_idx]
        active_option = options_dict[chosen_color]
        active_option.reset()

        while not done and ep_steps < max_steps:
            action = active_option.policy(state)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_steps += 1
            state = env.get_grid_state()
            done = terminated or truncated

            # Record the (first) order-change announcement
            event = info.get("order_change_event")
            if event is not None and change_step is None:
                change_step = ep_steps
                change_severity = (
                    event.severity.value if hasattr(event.severity, "value")
                    else str(event.severity)
                )

            # 1. Check natural option completion (key collected / target reached).
            # This is beta_o, not the objective-aware beta, so it is counted
            # separately and never enters ``switches``.
            if active_option.termination(state) >= 1.0:
                natural_completions += 1
                break

            # 2. Objective-aware strategy termination check
            unfulfilled = state.get("unfulfilled_order", [])
            goal = current_external_goal(state, chosen_color)
            mismatch = float(
                mismatch_detector.compute(state, active_option, goal)
            )

            # 3. Detection diagnostics (Student 1); behaviour-neutral
            if detectors:
                scores = {
                    name: float(det.compute(state, active_option, goal))
                    for name, det in detectors.items()
                }
                after_change = change_step is not None and ep_steps >= change_step
                if after_change:
                    for name, score in scores.items():
                        for tau in taus:
                            if first_detection[name][tau] is None and score > tau:
                                first_detection[name][tau] = ep_steps
                if collect_step_records:
                    step_records.append({
                        "step": ep_steps,
                        "severity": change_severity if after_change else None,
                        "after_change": after_change,
                        "option_is_obsolete": chosen_color not in unfulfilled,
                        "scores": scores,
                    })

            should_term = termination_strategy.should_terminate(
                state=state,
                active_option=active_option,
                current_goal=goal,
                mismatch_signal=mismatch,
                step_count=active_option.steps_executed,
                goal_changed=info.get("order_changed", False),
            )

            if should_term:
                switches += 1
                switch_timestamps.append(ep_steps)
                if (
                    decision_step is None
                    and change_step is not None
                    and ep_steps >= change_step
                ):
                    decision_step = ep_steps
                break

    # Compute chattering: switches occurring within <= 3 steps of previous switch
    chattering_count = 0
    for i in range(1, len(switch_timestamps)):
        if switch_timestamps[i] - switch_timestamps[i - 1] <= 3:
            chattering_count += 1

    success = len(state.get("unfulfilled_order", [])) == 0
    items = len(state.get("collected_items", []))
    return {
        "success": success,
        "steps": ep_steps,
        "items": items,
        "switches": switches,
        "natural_completions": natural_completions,
        "chatter": chattering_count,
        "reward": ep_reward,
        "change_step": change_step,
        "change_severity": change_severity,
        "detection_step": {
            name: {tau: first_detection[name][tau] for tau in taus}
            for name in detectors
        },
        "decision_step": decision_step,
        "step_records": step_records,
    }


def compute_distributional_stats(
    ep_steps: List[int],
    ep_items: List[int],
    ep_switches: Optional[List[int]],
    ep_chatter: Optional[List[int]],
    ep_rewards: List[float],
    max_steps: int,
    zetas: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0),
    ep_natural: Optional[List[int]] = None,
) -> dict:
    """Compute rich distributional metrics including P50, P95, P99, timeout rate, and net returns."""
    steps_arr = np.array(ep_steps, dtype=float)
    n = len(steps_arr)
    timeouts = int(np.sum(steps_arr >= max_steps))

    stats = {
        "mean_steps": float(np.mean(steps_arr)),
        "std_steps": float(np.std(steps_arr)),
        "p50_steps": float(np.percentile(steps_arr, 50)),
        "p25_steps": float(np.percentile(steps_arr, 25)),
        "p75_steps": float(np.percentile(steps_arr, 75)),
        "p95_steps": float(np.percentile(steps_arr, 95)),
        "p99_steps": float(np.percentile(steps_arr, 99)),
        "timeout_count": timeouts,
        "timeout_rate": timeouts / n if n > 0 else 0.0,
        "mean_items": float(np.mean(ep_items)),
        "mean_env_reward": float(np.mean(ep_rewards)),
    }

    if ep_switches is not None:
        sw_arr = np.array(ep_switches, dtype=float)
        ch_arr = np.array(ep_chatter, dtype=float) if ep_chatter is not None else np.zeros_like(sw_arr)
        # ``mean_switches`` stays strategy-only (beta-triggered interruptions).
        # Natural option completions (beta_o firing because the target key was
        # collected) are reported separately, and their sum is the total number
        # of option terminations per episode.
        stats["mean_switches"] = float(np.mean(sw_arr))
        nat_arr = (
            np.array(ep_natural, dtype=float) if ep_natural is not None
            else np.zeros_like(sw_arr)
        )
        stats["mean_natural_completions"] = float(np.mean(nat_arr))
        stats["mean_total_terminations"] = float(np.mean(sw_arr + nat_arr))
        stats["mean_chattering"] = float(np.mean(ch_arr))
        stats["chattering_rate"] = float(np.sum(ch_arr) / np.sum(sw_arr)) if np.sum(sw_arr) > 0 else 0.0

        # Net Return across deliberation cost zeta
        stats["net_return"] = {}
        for zeta in zetas:
            net_ret = np.array(ep_rewards) - zeta * sw_arr
            stats["net_return"][f"zeta_{zeta:.1f}"] = float(np.mean(net_ret))
    else:
        stats["mean_switches"] = None
        stats["mean_natural_completions"] = None
        stats["mean_total_terminations"] = None
        stats["mean_chattering"] = None
        stats["chattering_rate"] = None
        stats["net_return"] = {f"zeta_{z:.1f}": float(np.mean(ep_rewards)) for z in zetas}

    return stats


BENIGN_SEVERITIES = ("compatible", "decoy")


def compute_diagnostics(
    episodes: List[dict],
    detector_names: List[str],
    taus: Tuple[float, ...],
) -> dict:
    """Aggregate detection (Student 1) and decision (Student 2) statistics.

    Detection is a property of the mismatch signal M: an episode "detects" if M
    crosses tau at any step at or after t*.  Decision is a property of beta: an
    episode "decides" if the strategy fired a non-natural termination at or
    after t*.  Both are split by change severity, giving the false-positive
    rates on benign (compatible/decoy) changes and the true-positive rate /
    delay on conflicting ones.
    """
    with_change = [ep for ep in episodes if ep.get("change_step") is not None]
    benign = [ep for ep in with_change if ep.get("change_severity") in BENIGN_SEVERITIES]
    conflicting = [ep for ep in with_change if ep.get("change_severity") == "conflicting"]

    def _delay(ep, step_key_value):
        return None if step_key_value is None else step_key_value - ep["change_step"]

    detection: Dict[str, Dict[str, dict]] = {}
    for name in detector_names:
        per_tau: Dict[str, dict] = {}
        for tau in taus:
            fp = [
                1.0 if ep["detection_step"].get(name, {}).get(tau) is not None else 0.0
                for ep in benign
            ]
            tp = [
                1.0 if ep["detection_step"].get(name, {}).get(tau) is not None else 0.0
                for ep in conflicting
            ]
            delays = [
                d for d in (
                    _delay(ep, ep["detection_step"].get(name, {}).get(tau))
                    for ep in conflicting
                ) if d is not None
            ]
            per_tau[f"tau_{tau:g}"] = {
                "detection_false_positive_rate": float(np.mean(fp)) if fp else None,
                "detection_true_positive_rate": float(np.mean(tp)) if tp else None,
                "detection_delay_mean": float(np.mean(delays)) if delays else None,
                "detection_delay_std": float(np.std(delays)) if delays else None,
                "num_benign_episodes": len(benign),
                "num_conflicting_episodes": len(conflicting),
                "num_detected_conflicting": len(delays),
            }
        detection[name] = per_tau

    decision_fp = [1.0 if ep.get("decision_step") is not None else 0.0 for ep in benign]
    decision_delays = [
        _delay(ep, ep.get("decision_step"))
        for ep in with_change
        if ep.get("decision_step") is not None
    ]
    conflicting_decisions = [
        1.0 if ep.get("decision_step") is not None else 0.0 for ep in conflicting
    ]

    return {
        "num_episodes_with_change": len(with_change),
        "num_benign_episodes": len(benign),
        "num_conflicting_episodes": len(conflicting),
        "detection": detection,
        "decision_false_positive_rate": (
            float(np.mean(decision_fp)) if decision_fp else None
        ),
        "decision_true_positive_rate": (
            float(np.mean(conflicting_decisions)) if conflicting_decisions else None
        ),
        "decision_delay_mean": (
            float(np.mean(decision_delays)) if decision_delays else None
        ),
        "decision_delay_std": (
            float(np.std(decision_delays)) if decision_delays else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Item Sequential Order Benchmark.")
    parser.add_argument("--dqn_checkpoint", required=True)
    parser.add_argument("--meta_checkpoint", default=None)
    parser.add_argument("--learned_checkpoint", default=None)
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--layout", choices=["open", "four_rooms"], default="four_rooms")
    parser.add_argument("--num_keys", type=int, default=4)
    parser.add_argument("--order_length", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--goal_change_mode", choices=["fixed", "random", "progress_conditioned"], default="fixed")
    parser.add_argument("--goal_change_step", type=int, default=35)
    parser.add_argument("--goal_change_range", type=int, nargs=2, default=[10, 60], help="Range for random change step [min, max]")
    parser.add_argument("--change_severity", choices=["conflicting", "compatible", "decoy"], default="conflicting")
    parser.add_argument("--decoy_duration", type=int, default=10)
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--include_watchdog", action="store_true", default=True, help="Include learned_watchdog ablation")
    parser.add_argument("--no_watchdog", dest="include_watchdog", action="store_false")
    parser.add_argument("--watchdog_timeout", type=int, default=30)
    parser.add_argument("--include_bfs", action="store_true", default=False, help="Include BFS Action Oracle as an optimal ceiling baseline")
    parser.add_argument(
        "--mismatch_type", choices=sorted(DETECTOR_CLASSES), default="goal_identity",
        help="Detector whose M(s, o, g) is fed to the termination strategies.",
    )
    parser.add_argument(
        "--mismatch_thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7],
        help="Tau grid: one mismatch_threshold strategy per value, and the "
             "thresholds at which detection statistics are reported.",
    )
    parser.add_argument(
        "--no_detector_diagnostics", dest="detector_diagnostics",
        action="store_false", default=True,
        help="Skip the per-step evaluation of all four detectors (faster, but "
             "no detection-FP / detection-delay / ROC output).",
    )
    parser.add_argument(
        "--roc_strategy", default="goal_reached",
        help="Strategy whose step-level detector scores feed the ROC/PR curves. "
             "Defaults to goal_reached, under which the option persists after "
             "the change so post-change mismatch is actually observable.",
    )
    parser.add_argument("--output_dir", default="results/multi_item_benchmark")
    args = parser.parse_args()

    # Load primitive DQN
    primitive_agent = GoalConditionedDQN.load(args.dqn_checkpoint, device=args.device)
    primitive_agent.eval_mode = True

    goal_colors = ["red", "blue", "green", "yellow"][:args.num_keys]
    options_dict = {
        color: RLNavigateToOption(color, primitive_agent)
        for color in goal_colors
    }

    # Load Master Meta-Policy
    meta_policy = SMDPMetaPolicyDQN(goal_colors=goal_colors, grid_size=args.grid_size, device=args.device)
    if args.meta_checkpoint:
        if not Path(args.meta_checkpoint).exists():
            raise FileNotFoundError(f"Meta-policy checkpoint not found: {args.meta_checkpoint}")
        print(f"Loading Master Meta-Policy from {args.meta_checkpoint}...")
        meta_policy.load(args.meta_checkpoint)

    # Mismatch detectors: one drives beta, all four are logged for diagnostics.
    taus = tuple(sorted(set(float(t) for t in args.mismatch_thresholds)))
    all_detectors = make_detectors()
    mismatch_detector = all_detectors[args.mismatch_type]
    diagnostic_detectors = all_detectors if args.detector_diagnostics else {}
    detector_names = sorted(diagnostic_detectors)

    # Initialize strategies
    strategies = {
        "fixed_duration": FixedDurationTermination(fixed_steps=15),
        "goal_reached": GoalReachedTermination(),
        "immediate": ImmediateTermination(),
        "value_based": ValueBasedTermination(deliberation_cost=2.0),
        "delib_cost_0": DeliberationCostTermination(base_cost=0.0),
        "delib_cost_2": DeliberationCostTermination(base_cost=2.0),
        "delib_cost_5": DeliberationCostTermination(base_cost=5.0),
    }
    for tau in taus:
        strategies[f"mismatch_threshold_{tau:g}"] = MismatchThresholdTermination(
            threshold=tau
        )

    if args.learned_checkpoint:
        if not Path(args.learned_checkpoint).exists():
            raise FileNotFoundError(f"Learned termination checkpoint not found: {args.learned_checkpoint}")
        print(f"Loading Learned Termination controller from {args.learned_checkpoint}...")
        learned_strat = LearnedTermination(
            goal_colors=goal_colors,
            grid_size=args.grid_size,
            checkpoint_path=args.learned_checkpoint,
            device=args.device,
        )
        strategies["learned"] = learned_strat
        if args.include_watchdog:
            strategies["learned_watchdog"] = WatchdogTerminationWrapper(
                learned_strat, max_option_steps=args.watchdog_timeout
            )

    goal_change_config = {
        "change_step_mode": args.goal_change_mode,
        "fixed_change_step": args.goal_change_step,
        "change_step_range": tuple(args.goal_change_range),
        "severity": args.change_severity,
        "decoy_duration": args.decoy_duration,
    }

    results = {
        "flat_rl": {"successes": 0, "steps": [], "items": [], "rewards": []}
    }
    if args.include_bfs:
        results["oracle_bfs"] = {"successes": 0, "steps": [], "items": [], "rewards": []}

    for name in strategies:
        results[name] = {"successes": 0, "steps": [], "items": [], "switches": [], "natural": [], "chatter": [], "rewards": []}

    # Per-strategy episode diagnostics (detection / decision timing) and the
    # step-level detector scores used for the ROC/PR curves.
    episode_diagnostics: Dict[str, List[dict]] = {name: [] for name in strategies}
    roc_step_records: List[dict] = []

    timing_label = (
        f"Step={args.goal_change_step}" if args.goal_change_mode == "fixed"
        else f"Random [{args.goal_change_range[0]}-{args.goal_change_range[1]}]" if args.goal_change_mode == "random"
        else "Progress-Conditioned"
    )

    print("=" * 115)
    print(f"RUNNING MATCHED MULTI-ITEM BENCHMARK ({args.num_episodes} Episodes | Severity={args.change_severity.upper()} | Timing={timing_label})")
    if args.include_bfs:
        print(f"  * Including BFS Action Oracle benchmark ceiling (--include_bfs)")
    print("=" * 115)

    for ep in range(args.num_episodes):
        ep_seed = args.seed + ep

        # Optional: Evaluate BFS Oracle on this seed
        if args.include_bfs:
            env = MultiItemEnv(
                grid_size=args.grid_size,
                layout=args.layout,
                num_keys=args.num_keys,
                order_length=args.order_length,
                max_steps=args.max_steps,
                goal_change_config=goal_change_config,
                seed=ep_seed,
            )
            b_succ, b_steps, b_items, b_rew = run_bfs_oracle_episode(env, args.max_steps)
            results["oracle_bfs"]["successes"] += int(b_succ)
            results["oracle_bfs"]["steps"].append(b_steps)
            results["oracle_bfs"]["items"].append(b_items)
            results["oracle_bfs"]["rewards"].append(b_rew)

        # 1. Evaluate Flat RL on this seed
        env = MultiItemEnv(
            grid_size=args.grid_size,
            layout=args.layout,
            num_keys=args.num_keys,
            order_length=args.order_length,
            max_steps=args.max_steps,
            goal_change_config=goal_change_config,
            seed=ep_seed,
        )
        f_succ, f_steps, f_items, f_rew = run_flat_rl_episode(env, primitive_agent, args.max_steps)
        results["flat_rl"]["successes"] += int(f_succ)
        results["flat_rl"]["steps"].append(f_steps)
        results["flat_rl"]["items"].append(f_items)
        results["flat_rl"]["rewards"].append(f_rew)

        # 2. Evaluate all HRL strategies on the EXACT SAME seed
        for strat_name, strat_obj in strategies.items():
            env = MultiItemEnv(
                grid_size=args.grid_size,
                layout=args.layout,
                num_keys=args.num_keys,
                order_length=args.order_length,
                max_steps=args.max_steps,
                goal_change_config=goal_change_config,
                seed=ep_seed,
            )
            outcome = run_hrl_episode(
                env=env,
                meta_policy=meta_policy,
                options_dict=options_dict,
                termination_strategy=strat_obj,
                max_steps=args.max_steps,
                goal_colors=goal_colors,
                mismatch_detector=mismatch_detector,
                diagnostic_detectors=diagnostic_detectors,
                taus=taus,
                collect_step_records=(
                    args.detector_diagnostics and strat_name == args.roc_strategy
                ),
            )
            results[strat_name]["successes"] += int(outcome["success"])
            results[strat_name]["steps"].append(outcome["steps"])
            results[strat_name]["items"].append(outcome["items"])
            results[strat_name]["switches"].append(outcome["switches"])
            results[strat_name]["natural"].append(outcome["natural_completions"])
            results[strat_name]["chatter"].append(outcome["chatter"])
            results[strat_name]["rewards"].append(outcome["reward"])
            episode_diagnostics[strat_name].append({
                "episode": ep,
                "change_step": outcome["change_step"],
                "change_severity": outcome["change_severity"],
                "detection_step": outcome["detection_step"],
                "decision_step": outcome["decision_step"],
            })
            roc_step_records.extend(outcome["step_records"])

        if (ep + 1) % 50 == 0 or ep + 1 == args.num_episodes:
            print(f"Progress: {ep + 1}/{args.num_episodes} paired episodes completed...")

    # Compute rich stats
    computed_stats = {}
    if args.include_bfs and "oracle_bfs" in results:
        b_stats = compute_distributional_stats(
            ep_steps=results["oracle_bfs"]["steps"],
            ep_items=results["oracle_bfs"]["items"],
            ep_switches=None,
            ep_chatter=None,
            ep_rewards=results["oracle_bfs"]["rewards"],
            max_steps=args.max_steps,
        )
        b_stats["success_rate"] = results["oracle_bfs"]["successes"] / args.num_episodes
        computed_stats["oracle_bfs"] = b_stats

    f_stats = compute_distributional_stats(
        ep_steps=results["flat_rl"]["steps"],
        ep_items=results["flat_rl"]["items"],
        ep_switches=None,
        ep_chatter=None,
        ep_rewards=results["flat_rl"]["rewards"],
        max_steps=args.max_steps,
    )
    f_stats["success_rate"] = results["flat_rl"]["successes"] / args.num_episodes
    computed_stats["flat_rl"] = f_stats

    for name in strategies:
        h_stats = compute_distributional_stats(
            ep_steps=results[name]["steps"],
            ep_items=results[name]["items"],
            ep_switches=results[name]["switches"],
            ep_chatter=results[name]["chatter"],
            ep_rewards=results[name]["rewards"],
            max_steps=args.max_steps,
            ep_natural=results[name]["natural"],
        )
        h_stats["success_rate"] = results[name]["successes"] / args.num_episodes

        # Detection (Student 1) vs decision (Student 2) diagnostics.
        h_stats["diagnostics"] = compute_diagnostics(
            episode_diagnostics[name], detector_names, taus
        )

        # Regret in primitive agent actions against the paired clairvoyant
        # action oracle (same seeds, same layout, decoys ignored).
        if args.include_bfs and "oracle_bfs" in results:
            regret_series = [
                int(s) - int(o)
                for s, o in zip(results[name]["steps"], results["oracle_bfs"]["steps"])
            ]
            results[name]["regret"] = regret_series
            h_stats["regret_mean"] = float(np.mean(regret_series))
            h_stats["regret_std"] = float(np.std(regret_series))
            h_stats["regret_ci"] = bootstrap_mean_ci(regret_series)
        computed_stats[name] = h_stats

    if args.include_bfs and "oracle_bfs" in results:
        for baseline in ("flat_rl", "oracle_bfs"):
            regret_series = [
                int(s) - int(o)
                for s, o in zip(results[baseline]["steps"], results["oracle_bfs"]["steps"])
            ]
            results[baseline]["regret"] = regret_series
            computed_stats[baseline]["regret_mean"] = float(np.mean(regret_series))
            computed_stats[baseline]["regret_std"] = float(np.std(regret_series))
            computed_stats[baseline]["regret_ci"] = bootstrap_mean_ci(regret_series)

    # ROC / PR curves for the four detectors from the reference trajectory
    roc_payload = None
    if args.detector_diagnostics and roc_step_records:
        curves = compute_detector_curves(roc_step_records, detectors=detector_names)
        roc_payload = {
            "reference_strategy": args.roc_strategy,
            "num_steps": len(roc_step_records),
            "auc": summarize_auc(curves),
            "curves": curves_to_dict(curves),
        }

    # Print Summary Table
    print("\n" + "=" * 125)
    print(f"MULTI-ITEM BENCHMARK RESULTS ({args.num_episodes} Paired Episodes | Severity: {args.change_severity} | Timing: {timing_label})")
    print("=" * 125)
    header = (
        f"{'Agent / Strategy':<30} | {'Success':<8} | {'P50 (Med)':<9} | {'P95':<6} | {'P99':<6} | "
        f"{'Mean ± Std':<16} | {'Timeouts':<8} | {'Switches':<8} | {'Natural':<8} | {'TotTerm':<8} | {'Chatter':<8} | {'Net Ret(ζ=2)':<12}"
    )
    print(header)
    print("-" * len(header))

    # BFS Oracle line if requested
    if args.include_bfs and "oracle_bfs" in computed_stats:
        b = computed_stats["oracle_bfs"]
        print(
            f"{'Oracle (BFS Optimal)':<30} | {b['success_rate']:6.1%}  | {b['p50_steps']:7.1f}   | "
            f"{b['p95_steps']:5.0f}  | {b['p99_steps']:5.0f}  | {b['mean_steps']:5.1f} ± {b['std_steps']:<6.1f} | "
            f"{b['timeout_rate']:6.1%}  | {'N/A':<8} | {'N/A':<8} | {'N/A':<8} | {'N/A':<8} | {b['net_return']['zeta_2.0']:10.2f}"
        )
        print("-" * len(header))

    # Flat RL line
    f = computed_stats["flat_rl"]
    print(
        f"{'Flat RL (1-step reactive)':<30} | {f['success_rate']:6.1%}  | {f['p50_steps']:7.1f}   | "
        f"{f['p95_steps']:5.0f}  | {f['p99_steps']:5.0f}  | {f['mean_steps']:5.1f} ± {f['std_steps']:<6.1f} | "
        f"{f['timeout_rate']:6.1%}  | {'N/A':<8} | {'N/A':<8} | {'N/A':<8} | {'N/A':<8} | {f['net_return']['zeta_2.0']:10.2f}"
    )
    print("-" * len(header))

    for name in strategies:
        h = computed_stats[name]
        chatter_str = f"{h['mean_chattering']:4.1f}" if h['mean_chattering'] is not None else "0.0"
        print(
            f"{'HRL [' + name + ']':<30} | {h['success_rate']:6.1%}  | {h['p50_steps']:7.1f}   | "
            f"{h['p95_steps']:5.0f}  | {h['p99_steps']:5.0f}  | {h['mean_steps']:5.1f} ± {h['std_steps']:<6.1f} | "
            f"{h['timeout_rate']:6.1%}  | {h['mean_switches']:6.1f}   | "
            f"{h['mean_natural_completions']:6.1f}   | {h['mean_total_terminations']:6.1f}   | "
            f"{chatter_str:<8} | {h['net_return']['zeta_2.0']:10.2f}"
        )

    print("=" * 125)

    # ---- Decision (Student 2) table: one row per termination strategy -------
    print("\nDECISION (beta) DIAGNOSTICS — strategy-triggered switches after the change")
    dec_header = (
        f"{'Strategy':<26} | {'Decision FP':<11} | {'Decision TP':<11} | "
        f"{'Decision delay (mean ± std)':<28} | {'Switches/ep':<11} | {'Natural/ep':<11} | {'TotTerm/ep':<11}"
    )
    print(dec_header)
    print("-" * len(dec_header))
    for name in strategies:
        d = computed_stats[name]["diagnostics"]
        fp = d["decision_false_positive_rate"]
        tp = d["decision_true_positive_rate"]
        dm, ds = d["decision_delay_mean"], d["decision_delay_std"]
        print(
            f"{name:<26} | {(f'{fp:.1%}' if fp is not None else 'n/a'):<11} | "
            f"{(f'{tp:.1%}' if tp is not None else 'n/a'):<11} | "
            f"{(f'{dm:.2f} ± {ds:.2f}' if dm is not None else 'n/a'):<28} | "
            f"{computed_stats[name]['mean_switches']:<11.2f} | "
            f"{computed_stats[name]['mean_natural_completions']:<11.2f} | "
            f"{computed_stats[name]['mean_total_terminations']:<11.2f}"
        )

    # ---- Detection (Student 1) table: one row per detector x tau ------------
    if args.detector_diagnostics:
        ref = args.roc_strategy if args.roc_strategy in strategies else next(iter(strategies))
        print(
            f"\nDETECTION (M) DIAGNOSTICS — measured on the '{ref}' trajectory, "
            "where the option persists after the change"
        )
        det_header = (
            f"{'Detector':<16} | {'tau':<6} | {'Detection FP':<12} | {'Detection TP':<12} | "
            f"{'Detection delay (mean ± std)':<28}"
        )
        print(det_header)
        print("-" * len(det_header))
        ref_diag = computed_stats[ref]["diagnostics"]["detection"]
        for det_name in detector_names:
            for tau in taus:
                s = ref_diag[det_name][f"tau_{tau:g}"]
                fp, tp = s["detection_false_positive_rate"], s["detection_true_positive_rate"]
                dm, ds = s["detection_delay_mean"], s["detection_delay_std"]
                print(
                    f"{det_name:<16} | {tau:<6.2f} | "
                    f"{(f'{fp:.1%}' if fp is not None else 'n/a'):<12} | "
                    f"{(f'{tp:.1%}' if tp is not None else 'n/a'):<12} | "
                    f"{(f'{dm:.2f} ± {ds:.2f}' if dm is not None else 'n/a'):<28}"
                )

        if roc_payload:
            print("\nDETECTOR ROC / PR (all steps of the reference trajectory)")
            print(f"{'Detector':<16} | {'AUROC':<8} | {'AUPRC':<8} | {'#pos':<8} | {'#neg':<8}")
            for det_name, auc in sorted(roc_payload["auc"].items()):
                print(
                    f"{det_name:<16} | {auc['auroc']:<8.3f} | {auc['auprc']:<8.3f} | "
                    f"{auc['num_positive']:<8} | {auc['num_negative']:<8}"
                )

    if args.include_bfs:
        print("\nREGRET vs the paired clairvoyant action oracle (primitive actions)")
        print(f"{'Agent / Strategy':<26} | {'Mean ± Std':<18} | {'95% CI':<22}")
        for name in ["flat_rl"] + list(strategies):
            st = computed_stats[name]
            if "regret_mean" not in st:
                continue
            ci = st["regret_ci"]
            print(
                f"{name:<26} | {st['regret_mean']:7.2f} ± {st['regret_std']:<8.2f} | "
                f"[{ci['ci_lower']:7.2f}, {ci['ci_upper']:7.2f}]"
            )
    print("=" * 125)

    # Save to output_dir
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_data = {
        "num_episodes": args.num_episodes,
        "change_severity": args.change_severity,
        "goal_change_mode": args.goal_change_mode,
        "goal_change_step": args.goal_change_step,
        "goal_change_range": args.goal_change_range,
        "timing_label": timing_label,
        "include_bfs": args.include_bfs,
        "mismatch_type": args.mismatch_type,
        "mismatch_thresholds": list(taus),
        "roc_strategy": args.roc_strategy,
        "switching_frequency_definition": (
            "strategy-triggered terminations only; natural option completion "
            "breaks the inner loop before beta is consulted"
        ),
        "metrics": computed_stats,
        "detector_roc": roc_payload,
        "raw_series": {
            "flat_rl": {
                "steps": results["flat_rl"]["steps"],
                "items": results["flat_rl"]["items"],
                "rewards": results["flat_rl"]["rewards"],
                **({"regret": results["flat_rl"]["regret"]} if "regret" in results["flat_rl"] else {}),
            },
            **{
                k: {
                    "steps": results[k]["steps"],
                    "items": results[k]["items"],
                    "switches": results[k]["switches"],
                    "natural_completions": results[k]["natural"],
                    "chatter": results[k]["chatter"],
                    "rewards": results[k]["rewards"],
                    **({"regret": results[k]["regret"]} if "regret" in results[k] else {}),
                }
                for k in strategies
            }
        },
        "episode_diagnostics": {
            k: [
                {
                    **ep,
                    # JSON object keys must be strings.
                    "detection_step": {
                        det: {f"tau_{tau:g}": step for tau, step in per_tau.items()}
                        for det, per_tau in ep["detection_step"].items()
                    },
                }
                for ep in eps
            ]
            for k, eps in episode_diagnostics.items()
        },
    }
    if args.include_bfs and "oracle_bfs" in results:
        summary_data["raw_series"]["oracle_bfs"] = {
            "steps": results["oracle_bfs"]["steps"],
            "items": results["oracle_bfs"]["items"],
            "rewards": results["oracle_bfs"]["rewards"],
            **({"regret": results["oracle_bfs"]["regret"]} if "regret" in results["oracle_bfs"] else {}),
        }

    fname = f"multi_item_benchmark_{args.change_severity}_{args.goal_change_mode}.json"
    legacy_fname = f"multi_item_benchmark_{args.change_severity}.json"
    with open(out_path / fname, "w") as fp:
        json.dump(summary_data, fp, indent=2)
    with open(out_path / legacy_fname, "w") as fp:
        json.dump(summary_data, fp, indent=2)
    print(f"Saved benchmark results and raw episode series to {out_path}/{fname}")

    if roc_payload is not None:
        with open(out_path / "roc_data.json", "w") as fp:
            json.dump(roc_payload, fp, indent=2)

        # Compact step log. A single condition runs one severity, so its own
        # ROC has only one class; the scientific sweep pools these files across
        # severities to get a curve with both positives and negatives.
        with open(out_path / "detector_steps.jsonl", "w") as fp:
            for rec in roc_step_records:
                fp.write(json.dumps({
                    "severity": rec["severity"],
                    "after_change": rec["after_change"],
                    "option_is_obsolete": rec["option_is_obsolete"],
                    "scores": {k: round(v, 4) for k, v in rec["scores"].items()},
                }) + "\n")
        try:
            import matplotlib
            matplotlib.use("Agg")
            from hrl_termination.logging.plotting import plot_pr_curves, plot_roc_curves
            curves = compute_detector_curves(roc_step_records, detectors=detector_names)
            plot_roc_curves(
                curves, str(out_path / "roc_curves.png"),
                title=f"Detector ROC — {args.change_severity} / {timing_label}",
            )
            plot_pr_curves(
                curves, str(out_path / "pr_curves.png"),
                title=f"Detector PR — {args.change_severity} / {timing_label}",
            )
            print(f"Saved detector ROC/PR curves to {out_path}/roc_curves.png")
        except Exception as exc:  # plotting must never fail the benchmark
            print(f"Could not render ROC/PR figures: {exc}")


if __name__ == "__main__":
    main()
