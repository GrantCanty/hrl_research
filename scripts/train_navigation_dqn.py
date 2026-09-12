#!/usr/bin/env python3
"""Train the learned intra-option navigation policy."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.agents.train_navigation import train_navigation_dqn
from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Train goal-conditioned DQN navigation options.")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--grid_size", type=int, default=8)
    parser.add_argument("--num_keys", type=int, default=6)
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help="'uniform' scatters the keys over free interior cells; 'rooms' "
             "reproduces the old one-key-per-room layout (max 4 keys).",
    )
    parser.add_argument("--layout", choices=["open", "four_rooms"], default="open")
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0")
    parser.add_argument("--checkpoint", default="checkpoints/navigation_dqn.pt")
    parser.add_argument("--auxiliary_oracle_loss_weight", type=float, default=0.0)
    parser.add_argument("--min_epsilon", type=float, default=0.30)
    parser.add_argument("--replay_capacity", type=int, default=250_000)
    parser.add_argument("--replay_warmup", type=int, default=5_000)
    parser.add_argument("--successful_replay_fraction", type=float, default=0.0)
    parser.add_argument("--train_frequency", type=int, default=4)
    parser.add_argument("--target_update_interval", type=int, default=2_000)
    parser.add_argument("--evaluation_interval", type=int, default=500)
    parser.add_argument("--evaluation_episodes", type=int, default=100)
    parser.add_argument("--evaluation_seed", type=int, default=100_000)
    parser.add_argument(
        "--dueling", action="store_true",
        help="Use Dueling Q-Network architecture (Wang et al., 2016).",
    )
    args = parser.parse_args()
    def _format_loss(l: float | int | None) -> str:
        return f"{l:.6f}" if l is not None else "N/A"

    def progress(
        episode: int,
        success: float,
        losses: dict[str, float | int | None],
    ) -> None:
        print(
            f"[Navigation DQN] episode {episode:4d} | recent success {success:.1%} | "
            f"total {_format_loss(losses['mean_total_loss'])} | "
            f"TD {_format_loss(losses['mean_td_loss'])} | "
            f"aux raw {_format_loss(losses['mean_auxiliary_loss'])} | "
            f"aux weighted {_format_loss(losses['mean_weighted_auxiliary_loss'])}"
        )

    def evaluation_progress(
        episode: int, evaluation: dict[str, object], is_best: bool
    ) -> None:
        success = float(evaluation["success_rate"])
        by_relation = evaluation["by_target_relation"]
        relation_text = ", ".join(
            f"{name}={metrics['success_rate']:.1%}"
            if metrics["success_rate"] is not None else f"{name}=N/A"
            for name, metrics in by_relation.items()
        )
        saved_labels = []
        if is_best:
            saved_labels.append("saved best success-ranked")
        if evaluation.get("is_best_oracle"):
            saved_labels.append("saved best oracle")
        saved = f" | {', '.join(saved_labels)}" if saved_labels else ""
        print(
            f"[Navigation DQN] greedy evaluation at episode {episode:4d} | "
            f"success {success:.1%}{saved}"
        )
        print(f"    {relation_text}")

    train_navigation_dqn(
        episodes=args.episodes, grid_size=args.grid_size, num_keys=args.num_keys,
        layout=args.layout, key_placement=args.key_placement,
        max_steps=args.max_steps, seed=args.seed, checkpoint_path=args.checkpoint,
        device=args.device,
        learning_rate=args.learning_rate,
        auxiliary_oracle_loss_weight=args.auxiliary_oracle_loss_weight,
        min_epsilon=args.min_epsilon,
        replay_capacity=args.replay_capacity,
        replay_warmup=args.replay_warmup,
        successful_replay_fraction=args.successful_replay_fraction,
        train_frequency=args.train_frequency,
        target_update_interval=args.target_update_interval,
        evaluation_interval=args.evaluation_interval,
        evaluation_episodes=args.evaluation_episodes,
        evaluation_seed=args.evaluation_seed,
        dueling=args.dueling,
        progress=progress,
        evaluation_progress=evaluation_progress,
    )
    print(f"[Navigation DQN] Saved best greedy policy to {args.checkpoint}")


if __name__ == "__main__":
    main()
