#!/usr/bin/env python3
"""
Master Comparison Benchmark: Flat RL vs HRL Across Option Termination Strategies
on Multi-Item Sequential Order Fulfillment.

Usage:
    python scripts/compare_multi_item_agents.py \
      --dqn_checkpoint checkpoints/primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt \
      --meta_checkpoint checkpoints/meta_policy_dqn.pt \
      --learned_checkpoint checkpoints/learned_termination.pt \
      --num_episodes 500 \
      --change_severity conflicting \
      --output_dir results/multi_item_benchmark
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
from hrl_termination.envs.multi_item_env import MultiItemEnv
from hrl_termination.options.meta_policy import SMDPMetaPolicyDQN
from hrl_termination.options.rl_navigate_to import RLNavigateToOption
from hrl_termination.termination.fixed_duration import FixedDurationTermination
from hrl_termination.termination.goal_reached import GoalReachedTermination
from hrl_termination.termination.immediate import ImmediateTermination
from hrl_termination.termination.value_based import ValueBasedTermination
from hrl_termination.termination.deliberation_cost import DeliberationCostTermination
from hrl_termination.termination.learned import LearnedTermination


def run_flat_rl_episode(
    env: MultiItemEnv,
    primitive_agent: GoalConditionedDQN,
    max_steps: int,
) -> Tuple[bool, int, int]:
    """Run one matched episode for Flat RL (1-step reactive)."""
    obs, info = env.reset()
    state = env.get_grid_state()
    ep_steps = 0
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
        prev_action = action
        ep_steps += 1
        state = env.get_grid_state()
        done = terminated or truncated

    success = len(state.get("unfulfilled_order", [])) == 0
    items = len(state.get("collected_items", []))
    return success, ep_steps, items


def run_hrl_episode(
    env: MultiItemEnv,
    meta_policy: SMDPMetaPolicyDQN,
    options_dict: dict,
    termination_strategy,
    max_steps: int,
    goal_colors: List[str],
) -> Tuple[bool, int, int, int]:
    """Run one matched episode for HRL under a specified termination strategy."""
    obs, info = env.reset()
    state = env.get_grid_state()
    ep_steps = 0
    switches = 0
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
                break

    success = len(state.get("unfulfilled_order", [])) == 0
    items = len(state.get("collected_items", []))
    return success, ep_steps, items, switches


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
    parser.add_argument("--goal_change_step", type=int, default=35)
    parser.add_argument("--change_severity", choices=["conflicting", "compatible", "decoy"], default="conflicting")
    parser.add_argument("--decoy_duration", type=int, default=10)
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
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

    # Load / initialize Master Meta-Policy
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
        strategies["learned"] = LearnedTermination(
            goal_colors=goal_colors,
            grid_size=args.grid_size,
            checkpoint_path=args.learned_checkpoint,
            device=args.device,
        )

    goal_change_config = {
        "fixed_change_step": args.goal_change_step,
        "severity": args.change_severity,
        "decoy_duration": args.decoy_duration,
    }

    results = {
        "flat_rl": {"successes": 0, "steps": [], "items": []}
    }
    for name in strategies:
        results[name] = {"successes": 0, "steps": [], "items": [], "switches": []}

    print("=" * 95)
    print(f"RUNNING MATCHED MULTI-ITEM BENCHMARK ({args.num_episodes} Episodes, Severity={args.change_severity.upper()})")
    print("=" * 95)

    for ep in range(args.num_episodes):
        ep_seed = args.seed + ep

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
        f_succ, f_steps, f_items = run_flat_rl_episode(env, primitive_agent, args.max_steps)
        results["flat_rl"]["successes"] += int(f_succ)
        results["flat_rl"]["steps"].append(f_steps)
        results["flat_rl"]["items"].append(f_items)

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
            h_succ, h_steps, h_items, h_switches = run_hrl_episode(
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

        if (ep + 1) % 50 == 0 or ep + 1 == args.num_episodes:
            print(f"Progress: {ep + 1}/{args.num_episodes} paired episodes completed...")

    # Print Summary Table
    print("\n" + "=" * 95)
    print(f"MULTI-ITEM BENCHMARK RESULTS ({args.num_episodes} Paired Episodes, Severity: {args.change_severity})")
    print("=" * 95)
    header = f"{'Agent / Strategy':<35} | {'Success Rate':<14} | {'Mean Total Steps':<18} | {'Items (/3)':<12} | {'Switches':<10}"
    print(header)
    print("-" * len(header))

    f_rate = results["flat_rl"]["successes"] / args.num_episodes
    f_mean_steps = float(np.mean(results["flat_rl"]["steps"]))
    f_mean_items = float(np.mean(results["flat_rl"]["items"]))
    print(f"{'Flat RL (1-step reactive baseline)':<35} | {f_rate:6.1%}         | {f_mean_steps:6.1f} ± {float(np.std(results['flat_rl']['steps'])):4.1f}      | {f_mean_items:4.2f}/3       | {'N/A':<10}")

    print("-" * len(header))
    for name in strategies:
        h_rate = results[name]["successes"] / args.num_episodes
        h_mean_steps = float(np.mean(results[name]["steps"]))
        h_mean_items = float(np.mean(results[name]["items"]))
        h_mean_switches = float(np.mean(results[name]["switches"]))
        print(f"{'HRL [' + name + ']':<35} | {h_rate:6.1%}         | {h_mean_steps:6.1f} ± {float(np.std(results[name]['steps'])):4.1f}      | {h_mean_items:4.2f}/3       | {h_mean_switches:4.1f}")

    print("=" * 95)

    # Save to output_dir
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_data = {
        "num_episodes": args.num_episodes,
        "change_severity": args.change_severity,
        "metrics": {
            k: {
                "success_rate": v["successes"] / args.num_episodes,
                "mean_steps": float(np.mean(v["steps"])),
                "std_steps": float(np.std(v["steps"])),
                "mean_items": float(np.mean(v["items"])),
                "mean_switches": float(np.mean(v["switches"])) if "switches" in v else None,
            }
            for k, v in results.items()
        }
    }
    with open(out_path / f"multi_item_benchmark_{args.change_severity}.json", "w") as fp:
        json.dump(summary_data, fp, indent=2)
    print(f"Saved benchmark results to {out_path}/multi_item_benchmark_{args.change_severity}.json")


if __name__ == "__main__":
    main()
