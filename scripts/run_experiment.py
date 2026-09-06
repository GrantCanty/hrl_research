#!/usr/bin/env python3
"""
Run a single experiment configuration.

Usage:
    python scripts/run_experiment.py
    python scripts/run_experiment.py --termination_strategy immediate --num_episodes 100
    python scripts/run_experiment.py --all_strategies --num_episodes 50
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS
from hrl_termination.experiments.configs import ExperimentConfig
from hrl_termination.experiments.runner import ExperimentRunner
from hrl_termination.logging.plotting import (
    plot_responsiveness_stability,
    plot_strategy_comparison,
)
from hrl_termination.logging.metrics import AggregateMetrics


ALL_STRATEGIES = [
    "fixed_duration", "goal_reached", "immediate", "mismatch_threshold",
    "value_based", "learned", "deliberation_cost",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a single HRL termination experiment."
    )

    # Environment
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--num_keys", type=int, default=6)
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help="'uniform' scatters the keys over free interior cells; 'rooms' "
             "reproduces the old one-key-per-room layout (max 4 keys).",
    )
    parser.add_argument("--layout", choices=["open", "four_rooms"], default="four_rooms")
    parser.add_argument("--max_steps", type=int, default=150)

    # Goal change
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
            "anchored change fires. Below 1 it always fires before any "
            "controller can have reached the key."
        ),
    )
    parser.add_argument(
        "--anchor_window", type=float, nargs=2, default=[0.25, 0.75],
        help="Fraction window an anchored_random change is drawn from.",
    )
    parser.add_argument("--goal_selection_reference", choices=["current_agent", "initial_agent"], default="initial_agent")
    parser.add_argument("--change_severity", type=str, default="conflicting")
    parser.add_argument("--num_switches", type=int, default=1,
                        help="Number of goal switches per episode (1 for single, 2+ for multi-goal).")

    # Mismatch
    parser.add_argument("--mismatch_type", type=str, default="goal_identity")
    parser.add_argument("--mismatch_threshold", type=float, default=0.5)

    # Termination
    parser.add_argument("--termination_strategy", type=str, default="fixed_duration",
                        choices=ALL_STRATEGIES)
    parser.add_argument("--deliberation_cost", type=float, default=2.0)
    parser.add_argument("--fixed_duration_steps", type=int, default=50)
    parser.add_argument("--learned_checkpoint", default=None,
                        help="Required when termination_strategy is 'learned'.")

    # Intra-option policy
    parser.add_argument("--intra_option_policy", choices=["dqn", "bfs"], default="dqn")
    parser.add_argument("--dqn_checkpoint", default="checkpoints/navigation_dqn.pt")
    parser.add_argument("--tie_margin", type=float, default=0.05,
                        help="Random tie-breaking among near-equal DQN Q-values (Q units); 0 = argmax.")

    # Experiment
    parser.add_argument("--num_episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--verbose", action="store_true")

    # Run all strategies
    parser.add_argument(
        "--all_strategies", action="store_true",
        help="Run all 6 termination strategies and compare."
    )

    return parser.parse_args()


def run_single(config: ExperimentConfig) -> AggregateMetrics:
    """Run a single experiment config."""
    runner = ExperimentRunner(config)
    metrics = runner.run()
    print(f"\n  Strategy: {metrics.termination_strategy}")
    print(f"  Success rate: {metrics.success_rate:.2%}")
    print(f"  Mean regret: {metrics.regret_mean:.1f} ± {metrics.regret_std:.1f}")
    print(f"  Switching freq (all): {metrics.switching_frequency_mean:.2f}")
    print(f"  Switching freq (strategy-triggered): "
          f"{metrics.strategy_switching_frequency_mean:.2f}")
    print(f"  Wasted steps: {metrics.wasted_steps_mean:.1f} "
          f"(oracle post-change optimum {metrics.oracle_steps_after_change_mean:.1f}, "
          f"ratio {metrics.wasted_steps_ratio:.2f})")
    print(f"  Detection FP rate: {metrics.detection_false_positive_rate:.2%} | "
          f"Decision FP rate: {metrics.decision_false_positive_rate:.2%}")
    return metrics


def main():
    args = parse_args()

    if args.all_strategies:
        # Run all strategies. 'learned' needs a trained checkpoint; rather than
        # silently evaluating an untrained network it is skipped with a notice.
        strategies = list(ALL_STRATEGIES)
        if "learned" in strategies and not args.learned_checkpoint:
            strategies.remove("learned")
            print(
                "NOTE: skipping the 'learned' strategy — pass --learned_checkpoint "
                "to include it (an untrained network would not be a valid baseline)."
            )

        all_metrics = []
        for strategy in strategies:
            print(f"\n{'='*60}")
            print(f"Running strategy: {strategy}")
            print(f"{'='*60}")

            config = ExperimentConfig(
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
                change_severity=args.change_severity,
                num_switches=args.num_switches,
                mismatch_type=args.mismatch_type,
                mismatch_threshold=args.mismatch_threshold,
                termination_strategy=strategy,
                deliberation_cost=args.deliberation_cost,
                fixed_duration_steps=args.fixed_duration_steps,
                intra_option_policy=args.intra_option_policy,
                dqn_checkpoint=args.dqn_checkpoint,
                learned_checkpoint=args.learned_checkpoint,
                tie_margin=args.tie_margin,
                num_episodes=args.num_episodes,
                seed=args.seed,
                output_dir=f"{args.output_dir}/{strategy}",
                verbose=args.verbose,
            )
            metrics = run_single(config)
            all_metrics.append(metrics)

        # Generate comparison plots
        print(f"\n{'='*60}")
        print("Generating comparison plots...")
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        plot_responsiveness_stability(
            all_metrics,
            output_path=str(output_dir / "responsiveness_stability.png"),
        )
        plot_strategy_comparison(
            all_metrics,
            output_path=str(output_dir / "strategy_comparison.png"),
        )
        print(f"Plots saved to {output_dir}/")

    else:
        # Run single strategy
        config = ExperimentConfig(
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
            change_severity=args.change_severity,
            num_switches=args.num_switches,
            mismatch_type=args.mismatch_type,
            mismatch_threshold=args.mismatch_threshold,
            termination_strategy=args.termination_strategy,
            deliberation_cost=args.deliberation_cost,
            fixed_duration_steps=args.fixed_duration_steps,
            intra_option_policy=args.intra_option_policy,
            dqn_checkpoint=args.dqn_checkpoint,
            learned_checkpoint=args.learned_checkpoint,
                tie_margin=args.tie_margin,
            num_episodes=args.num_episodes,
            seed=args.seed,
            output_dir=args.output_dir,
            verbose=args.verbose,
        )
        run_single(config)


if __name__ == "__main__":
    main()
