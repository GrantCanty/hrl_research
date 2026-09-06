#!/usr/bin/env python3
"""
Run a parameter sweep across multiple experiment configurations.

Usage:
    python scripts/run_sweep.py
    python scripts/run_sweep.py --strategies immediate value_based --deliberation_costs 0 1 2 3
    python scripts/run_sweep.py --parallel_configs 4 --num_episodes 100
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS
from hrl_termination.experiments.configs import SweepConfig
from hrl_termination.experiments.sweep import SweepRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a parameter sweep of HRL termination experiments."
    )

    parser.add_argument(
        "--strategies", nargs="+", type=str,
        default=["fixed_duration", "goal_reached", "immediate", "mismatch_threshold",
                 "value_based", "learned", "deliberation_cost"],
        help="Termination strategies to sweep over."
    )
    parser.add_argument(
        "--deliberation_costs", nargs="+", type=float,
        default=[0, 1, 2, 3, 5, 10],
        help="Deliberation cost values to sweep over."
    )
    parser.add_argument(
        "--mismatch_types", nargs="+", type=str,
        default=["goal_identity", "geometric", "value_based", "predictive"],
        help="Mismatch detector types to sweep over."
    )
    parser.add_argument(
        "--mismatch_thresholds", nargs="+", type=float,
        default=[0.3, 0.5, 0.7],
        help=(
            "Mismatch thresholds tau. Only detector-consuming strategies "
            "(mismatch_threshold) are run at every value; the others use the "
            "first value so the grid does not multiply needlessly."
        )
    )
    parser.add_argument(
        "--severities", nargs="+", type=str,
        default=["conflicting"],
        help="Change severities to sweep over."
    )

    # Fixed params
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--num_keys", type=int, default=6)
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help="'uniform' scatters the keys over free interior cells; 'rooms' "
             "reproduces the old one-key-per-room layout (max 4 keys).",
    )
    parser.add_argument("--layout", choices=["open", "four_rooms"], default="four_rooms")
    parser.add_argument("--max_steps", type=int, default=150)
    parser.add_argument(
        "--goal_change_mode", type=str, default="progress_conditioned",
        choices=[
            "fixed_step", "uniform_random", "progress_conditioned",
            "anchored", "anchored_random",
        ],
    )
    parser.add_argument("--goal_change_step", type=int, default=25,
                        help="Change step for --goal_change_mode fixed_step.")
    parser.add_argument(
        "--progress_threshold", type=float, default=0.5,
        help=(
            "Fraction of the BFS distance from the agent's reset position to "
            "the original goal key that must be covered before a "
            "progress_conditioned change fires."
        ),
    )
    parser.add_argument(
        "--anchor_fraction", type=float, default=0.5,
        help=(
            "Fraction of the primitive-action distance from the agent's reset "
            "pose to the original goal key at which an --goal_change_mode "
            "anchored change fires."
        ),
    )
    parser.add_argument(
        "--anchor_window", type=float, nargs=2, default=[0.25, 0.75],
        help="Fraction window an anchored_random change is drawn from.",
    )
    parser.add_argument("--goal_selection_reference", choices=["current_agent", "initial_agent"], default="initial_agent")
    parser.add_argument("--num_episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results/sweep")
    parser.add_argument("--intra_option_policy", choices=["dqn", "bfs"], default="dqn")
    parser.add_argument("--dqn_checkpoint", default="checkpoints/navigation_dqn.pt")
    parser.add_argument("--tie_margin", type=float, default=0.05,
                        help="Random tie-breaking among near-equal DQN Q-values (Q units); 0 = argmax.")
    parser.add_argument("--learned_checkpoint", default=None,
                        help="Required when 'learned' is among --strategies.")

    # Parallelism
    parser.add_argument("--parallel_configs", type=int, default=4)
    parser.add_argument("--parallel_episodes", type=int, default=1)

    return parser.parse_args()


def main():
    args = parse_args()

    sweep_config = SweepConfig(
        termination_strategies=args.strategies,
        deliberation_costs=args.deliberation_costs,
        mismatch_types=args.mismatch_types,
        mismatch_thresholds=args.mismatch_thresholds,
        change_severities=args.severities,
        grid_size=args.grid_size,
        num_keys=args.num_keys,
        layout=args.layout,
        key_placement=args.key_placement,
        max_steps=args.max_steps,
        goal_change_mode=args.goal_change_mode,
        goal_change_step=args.goal_change_step,
        progress_threshold=args.progress_threshold,
        anchor_fraction=args.anchor_fraction,
        anchor_window=tuple(args.anchor_window),
        goal_selection_reference=args.goal_selection_reference,
        num_episodes=args.num_episodes,
        base_seed=args.seed,
        output_dir=args.output_dir,
        intra_option_policy=args.intra_option_policy,
        dqn_checkpoint=args.dqn_checkpoint,
        learned_checkpoint=args.learned_checkpoint,
        tie_margin=args.tie_margin,
        max_parallel_configs=args.parallel_configs,
        parallel_episodes_per_config=args.parallel_episodes,
    )

    # Show sweep summary
    if "learned" in args.strategies and not args.learned_checkpoint:
        raise FileNotFoundError(
            "The 'learned' termination strategy needs --learned_checkpoint; "
            "without one the sweep would evaluate an untrained network."
        )

    configs = sweep_config.generate_configs()
    print(f"Sweep configuration:")
    print(f"  Strategies: {args.strategies}")
    print(f"  Deliberation costs: {args.deliberation_costs}")
    print(f"  Mismatch types: {args.mismatch_types}")
    print(f"  Severities: {args.severities}")
    print(f"  Total configs: {len(configs)}")
    print(f"  Episodes per config: {args.num_episodes}")
    print(f"  Total episodes: {len(configs) * args.num_episodes}")
    print(f"  Parallel configs: {args.parallel_configs}")
    print()

    runner = SweepRunner(sweep_config, max_parallel=args.parallel_configs)
    results = runner.run()

    # Print summary
    print(f"\n{'='*60}")
    print("Sweep Results Summary")
    print(f"{'='*60}")

    by_strategy = runner.get_results_by_strategy()
    for strategy, strategy_results in sorted(by_strategy.items()):
        valid = [r for r in strategy_results if "error" not in r]
        if not valid:
            continue
        avg_regret = sum(r["regret_mean"] for r in valid) / len(valid)
        avg_success = sum(r["success_rate"] for r in valid) / len(valid)
        avg_switch = sum(r["switching_frequency_mean"] for r in valid) / len(valid)
        print(f"\n  {strategy}:")
        print(f"    Avg regret: {avg_regret:.1f}")
        print(f"    Avg success: {avg_success:.2%}")
        print(f"    Avg switches: {avg_switch:.2f}")
        print(f"    Configs run: {len(valid)}")


if __name__ == "__main__":
    main()
