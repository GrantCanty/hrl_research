#!/usr/bin/env python3
"""Compare flat RL, BFS options, and RL options on matched test episodes."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.experiments.comparison import AgentComparisonRunner
from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS
from hrl_termination.experiments.configs import ExperimentConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run matched flat-vs-option comparisons.")
    parser.add_argument("--flat_checkpoint", required=True)
    parser.add_argument("--option_checkpoint", required=True)
    parser.add_argument("--tie_margin", type=float, default=0.05,
                        help="Random tie-breaking among near-equal DQN Q-values (Q units); 0 = argmax.")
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
        "--goal_change_mode",
        choices=[
            "fixed_step", "uniform_random", "progress_conditioned",
            "anchored", "anchored_random",
        ],
        default="fixed_step",
    )
    parser.add_argument("--goal_change_step", type=int, default=20)
    parser.add_argument(
        "--anchor_fraction", type=float, default=0.5,
        help="Fraction of the reset action distance to the goal key at which "
             "an --goal_change_mode anchored change fires.",
    )
    parser.add_argument(
        "--anchor_window", type=float, nargs=2, default=[0.25, 0.75],
        help="Fraction window an anchored_random change is drawn from.",
    )
    parser.add_argument("--change_severity", choices=["conflicting", "compatible", "decoy"], default="conflicting")
    parser.add_argument("--num_switches", type=int, default=1)
    parser.add_argument("--termination_strategy", choices=["fixed_duration", "goal_reached", "immediate", "mismatch_threshold", "value_based", "learned", "deliberation_cost"], default="immediate")
    parser.add_argument("--mismatch_type", choices=["goal_identity", "geometric", "value_based", "predictive"], default="goal_identity")
    parser.add_argument("--mismatch_threshold", type=float, default=0.5)
    parser.add_argument("--deliberation_cost", type=float, default=2.0)
    parser.add_argument("--learned_checkpoint", default=None,
                        help="Required when --termination_strategy learned.")
    parser.add_argument("--num_episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="results/agent_comparison")
    args = parser.parse_args()

    config = ExperimentConfig(
        grid_size=args.grid_size,
        num_keys=args.num_keys,
        key_placement=args.key_placement,
        layout=args.layout,
        max_steps=args.max_steps,
        goal_change_mode=args.goal_change_mode,
        goal_change_step=args.goal_change_step,
        anchor_fraction=args.anchor_fraction,
        anchor_window=tuple(args.anchor_window),
        change_severity=args.change_severity,
        num_switches=args.num_switches,
        termination_strategy=args.termination_strategy,
        mismatch_type=args.mismatch_type,
        mismatch_threshold=args.mismatch_threshold,
        deliberation_cost=args.deliberation_cost,
        learned_checkpoint=args.learned_checkpoint,
        tie_margin=args.tie_margin,
        num_episodes=args.num_episodes,
        seed=args.seed,
    )
    results = AgentComparisonRunner(
        config,
        flat_checkpoint=args.flat_checkpoint,
        option_checkpoint=args.option_checkpoint,
        output_dir=args.output_dir,
    ).run()
    for name, metrics in results.items():
        print(f"{name}: success={metrics.success_rate:.2%}, "
              f"regret={metrics.regret_mean:.1f} ± {metrics.regret_std:.1f}")
    print(f"Saved matched comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
