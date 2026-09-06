#!/usr/bin/env python3
"""Evaluate a flat goal-conditioned DQN with no options or termination rule."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS
from hrl_termination.experiments.configs import ExperimentConfig
from hrl_termination.experiments.flat_runner import FlatExperimentRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a flat DQN baseline.")
    parser.add_argument("--checkpoint", default="checkpoints/flat_dqn.pt")
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--num_keys", type=int, default=6)
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help="'uniform' scatters the keys over free interior cells; 'rooms' "
             "reproduces the old one-key-per-room layout (max 4 keys).",
    )
    parser.add_argument("--layout", choices=["open", "four_rooms"], default="four_rooms")
    parser.add_argument("--max_steps", type=int, default=150)
    parser.add_argument("--goal_change_mode", choices=["fixed_step", "uniform_random", "progress_conditioned"], default="fixed_step")
    parser.add_argument("--goal_change_step", type=int, default=20)
    parser.add_argument("--change_severity", choices=["conflicting", "compatible", "decoy"], default="conflicting")
    parser.add_argument("--num_switches", type=int, default=1)
    parser.add_argument("--num_episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="results/flat_dqn")
    args = parser.parse_args()

    config = ExperimentConfig(
        grid_size=args.grid_size,
        num_keys=args.num_keys,
        key_placement=args.key_placement,
        layout=args.layout,
        max_steps=args.max_steps,
        goal_change_mode=args.goal_change_mode,
        goal_change_step=args.goal_change_step,
        change_severity=args.change_severity,
        num_switches=args.num_switches,
        num_episodes=args.num_episodes,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    metrics = FlatExperimentRunner(config, args.checkpoint).run()
    print(f"Success rate: {metrics.success_rate:.2%}")
    print(f"Mean regret: {metrics.regret_mean:.1f} ± {metrics.regret_std:.1f}")
    print("Option switching and mismatch metrics are not applicable to flat control.")


if __name__ == "__main__":
    main()
