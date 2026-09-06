#!/usr/bin/env python3
"""Train the flat goal-conditioned RL baseline on dynamic-goal episodes."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.agents.train_flat_dqn import train_flat_dqn
from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a flat goal-conditioned DQN on dynamic-goal episodes."
    )
    parser.add_argument("--episodes", type=int, default=5_000)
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0")
    parser.add_argument("--checkpoint", default="checkpoints/flat_dqn.pt")
    args = parser.parse_args()

    def _format_loss(l: float | None) -> str:
        return f"{l:.6f}" if l is not None else "N/A"

    train_flat_dqn(
        episodes=args.episodes,
        grid_size=args.grid_size,
        num_keys=args.num_keys,
        layout=args.layout,
        key_placement=args.key_placement,
        max_steps=args.max_steps,
        goal_change_mode=args.goal_change_mode,
        goal_change_step=args.goal_change_step,
        change_severity=args.change_severity,
        num_switches=args.num_switches,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
        device=args.device,
        progress=lambda ep, success, loss: print(
            f"[Flat DQN]       episode {ep:4d} | recent success {success:.1%} | loss {_format_loss(loss)}"
        ),
    )
    print(f"[Flat DQN] Saved flat policy to {args.checkpoint}")


if __name__ == "__main__":
    main()
