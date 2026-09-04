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
- Optional BFS Action Oracle ceiling baseline (--include_bfs)

Usage:
    python scripts/compare_multi_item_agents.py \
      --dqn_checkpoint checkpoints/primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt \
      --meta_checkpoint checkpoints/meta_policy/meta_policy_dqn.best.pt \
      --learned_checkpoint checkpoints/learned_termination/learned_termination_last_meta.best.pt \
      --num_episodes 500 \
      --change_severity conflicting \
      --goal_change_mode random \
      --goal_change_range 10 60 \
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
from hrl_termination.options.meta_policy import SMDPMetaPolicyDQN
from hrl_termination.options.rl_navigate_to import RLNavigateToOption
from hrl_termination.termination.fixed_duration import FixedDurationTermination
from hrl_termination.termination.goal_reached import GoalReachedTermination
from hrl_termination.termination.immediate import ImmediateTermination
from hrl_termination.termination.value_based import ValueBasedTermination
from hrl_termination.termination.deliberation_cost import DeliberationCostTermination
from hrl_termination.termination.learned import LearnedTermination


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


def run_bfs_oracle_episode(
    env: MultiItemEnv,
    max_steps: int,
) -> Tuple[bool, int, int, float]:
    """Run one matched episode for the BFS Action Oracle baseline."""
    obs, info = env.reset()
    state = env.get_grid_state()
    ep_steps = 0
    ep_reward = 0.0
    done = False

    while not done and ep_steps < max_steps:
        unfulfilled = state.get("unfulfilled_order", [])
        if not unfulfilled:
            break
        current_target = unfulfilled[0]
        oracle = ActionDistanceOracle(current_target)
        acts = oracle.optimal_actions(state)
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
) -> Tuple[bool, int, int, int, int, float]:
    """Run one matched episode for HRL under a specified termination strategy.
    
    Returns:
        (success, ep_steps, items_collected, total_switches, chattering_count, ep_reward)
    """
    obs, info = env.reset()
    state = env.get_grid_state()
    ep_steps = 0
    switches = 0
    switch_timestamps: List[int] = []
    ep_reward = 0.0
    done = False
    termination_strategy.reset()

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

            # 1. Check natural option completion (key collected / target reached)
            if active_option.termination(state) >= 1.0:
                break

            # 2. Objective-aware strategy termination check
            unfulfilled = state.get("unfulfilled_order", [])
            current_external_goal = unfulfilled[0] if unfulfilled else chosen_color
            mismatch = 1.0 if chosen_color not in unfulfilled else 0.0

            should_term = termination_strategy.should_terminate(
                state=state,
                active_option=active_option,
                current_goal=current_external_goal,
                mismatch_signal=mismatch,
                step_count=active_option.steps_executed,
                goal_changed=info.get("order_changed", False),
            )

            if should_term:
                switches += 1
                switch_timestamps.append(ep_steps)
                break

    # Compute chattering: switches occurring within <= 3 steps of previous switch
    chattering_count = 0
    for i in range(1, len(switch_timestamps)):
        if switch_timestamps[i] - switch_timestamps[i - 1] <= 3:
            chattering_count += 1

    success = len(state.get("unfulfilled_order", [])) == 0
    items = len(state.get("collected_items", []))
    return success, ep_steps, items, switches, chattering_count, ep_reward


def compute_distributional_stats(
    ep_steps: List[int],
    ep_items: List[int],
    ep_switches: Optional[List[int]],
    ep_chatter: Optional[List[int]],
    ep_rewards: List[float],
    max_steps: int,
    zetas: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0),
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
        stats["mean_switches"] = float(np.mean(sw_arr))
        stats["mean_chattering"] = float(np.mean(ch_arr))
        stats["chattering_rate"] = float(np.sum(ch_arr) / np.sum(sw_arr)) if np.sum(sw_arr) > 0 else 0.0

        # Net Return across deliberation cost zeta
        stats["net_return"] = {}
        for zeta in zetas:
            net_ret = np.array(ep_rewards) - zeta * sw_arr
            stats["net_return"][f"zeta_{zeta:.1f}"] = float(np.mean(net_ret))
    else:
        stats["mean_switches"] = None
        stats["mean_chattering"] = None
        stats["chattering_rate"] = None
        stats["net_return"] = {f"zeta_{z:.1f}": float(np.mean(ep_rewards)) for z in zetas}

    return stats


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
        results[name] = {"successes": 0, "steps": [], "items": [], "switches": [], "chatter": [], "rewards": []}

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
            h_succ, h_steps, h_items, h_switches, h_chatter, h_rew = run_hrl_episode(
                env=env,
                meta_policy=meta_policy,
                options_dict=options_dict,
                termination_strategy=strat_obj,
                max_steps=args.max_steps,
                goal_colors=goal_colors,
            )
            results[strat_name]["successes"] += int(h_succ)
            results[strat_name]["steps"].append(h_steps)
            results[strat_name]["items"].append(h_items)
            results[strat_name]["switches"].append(h_switches)
            results[strat_name]["chatter"].append(h_chatter)
            results[strat_name]["rewards"].append(h_rew)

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
        )
        h_stats["success_rate"] = results[name]["successes"] / args.num_episodes
        computed_stats[name] = h_stats

    # Print Summary Table
    print("\n" + "=" * 125)
    print(f"MULTI-ITEM BENCHMARK RESULTS ({args.num_episodes} Paired Episodes | Severity: {args.change_severity} | Timing: {timing_label})")
    print("=" * 125)
    header = (
        f"{'Agent / Strategy':<30} | {'Success':<8} | {'P50 (Med)':<9} | {'P95':<6} | {'P99':<6} | "
        f"{'Mean ± Std':<16} | {'Timeouts':<8} | {'Switches':<8} | {'Chatter':<8} | {'Net Ret(ζ=2)':<12}"
    )
    print(header)
    print("-" * len(header))

    # BFS Oracle line if requested
    if args.include_bfs and "oracle_bfs" in computed_stats:
        b = computed_stats["oracle_bfs"]
        print(
            f"{'Oracle (BFS Optimal)':<30} | {b['success_rate']:6.1%}  | {b['p50_steps']:7.1f}   | "
            f"{b['p95_steps']:5.0f}  | {b['p99_steps']:5.0f}  | {b['mean_steps']:5.1f} ± {b['std_steps']:<6.1f} | "
            f"{b['timeout_rate']:6.1%}  | {'N/A':<8} | {'N/A':<8} | {b['net_return']['zeta_2.0']:10.2f}"
        )
        print("-" * len(header))

    # Flat RL line
    f = computed_stats["flat_rl"]
    print(
        f"{'Flat RL (1-step reactive)':<30} | {f['success_rate']:6.1%}  | {f['p50_steps']:7.1f}   | "
        f"{f['p95_steps']:5.0f}  | {f['p99_steps']:5.0f}  | {f['mean_steps']:5.1f} ± {f['std_steps']:<6.1f} | "
        f"{f['timeout_rate']:6.1%}  | {'N/A':<8} | {'N/A':<8} | {f['net_return']['zeta_2.0']:10.2f}"
    )
    print("-" * len(header))

    for name in strategies:
        h = computed_stats[name]
        chatter_str = f"{h['mean_chattering']:4.1f}" if h['mean_chattering'] is not None else "0.0"
        print(
            f"{'HRL [' + name + ']':<30} | {h['success_rate']:6.1%}  | {h['p50_steps']:7.1f}   | "
            f"{h['p95_steps']:5.0f}  | {h['p99_steps']:5.0f}  | {h['mean_steps']:5.1f} ± {h['std_steps']:<6.1f} | "
            f"{h['timeout_rate']:6.1%}  | {h['mean_switches']:6.1f}   | {chatter_str:<8} | {h['net_return']['zeta_2.0']:10.2f}"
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
        "metrics": computed_stats,
        "raw_series": {
            "flat_rl": {
                "steps": results["flat_rl"]["steps"],
                "items": results["flat_rl"]["items"],
                "rewards": results["flat_rl"]["rewards"],
            },
            **{
                k: {
                    "steps": results[k]["steps"],
                    "items": results[k]["items"],
                    "switches": results[k]["switches"],
                    "chatter": results[k]["chatter"],
                    "rewards": results[k]["rewards"],
                }
                for k in strategies
            }
        }
    }
    if args.include_bfs and "oracle_bfs" in results:
        summary_data["raw_series"]["oracle_bfs"] = {
            "steps": results["oracle_bfs"]["steps"],
            "items": results["oracle_bfs"]["items"],
            "rewards": results["oracle_bfs"]["rewards"],
        }

    fname = f"multi_item_benchmark_{args.change_severity}_{args.goal_change_mode}.json"
    legacy_fname = f"multi_item_benchmark_{args.change_severity}.json"
    with open(out_path / fname, "w") as fp:
        json.dump(summary_data, fp, indent=2)
    with open(out_path / legacy_fname, "w") as fp:
        json.dump(summary_data, fp, indent=2)
    print(f"Saved benchmark results and raw episode series to {out_path}/{fname}")


if __name__ == "__main__":
    main()
