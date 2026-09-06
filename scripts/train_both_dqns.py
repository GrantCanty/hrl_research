#!/usr/bin/env python3
"""Launch flat and traversal DQN training concurrently on two GPUs.

Each child process sees exactly one GPU, exposed as ``cuda:0``. This works in
single-session environments such as Kaggle where one notebook command must
start both jobs.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).parent.parent


def _child_environment(gpu_id: str) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    return env


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train flat and traversal DQNs concurrently on two GPUs."
    )
    parser.add_argument("--gpus", default="0,1", help="Two physical GPU IDs, e.g. 0,1")
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--num_keys", type=int, default=6)
    parser.add_argument("--layout", choices=["open", "four_rooms"], default="four_rooms")
    parser.add_argument("--max_steps", type=int, default=150)
    parser.add_argument("--traversal_episodes", type=int, default=5_000)
    parser.add_argument("--flat_episodes", type=int, default=5_000)
    parser.add_argument("--goal_change_step", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    args = parser.parse_args()

    gpu_ids = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if len(gpu_ids) != 2:
        parser.error("--gpus must specify exactly two GPU IDs, for example 0,1")

    checkpoint_dir = ROOT / args.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    common = [
        "--layout", args.layout,
        "--grid_size", str(args.grid_size),
        "--num_keys", str(args.num_keys),
        "--max_steps", str(args.max_steps),
    ]
    traversal_command = [
        sys.executable, str(ROOT / "scripts/train_navigation_dqn.py"),
        *common,
        "--episodes", str(args.traversal_episodes),
        "--seed", str(args.seed),
        "--device", "cuda:0",
        "--checkpoint", str(checkpoint_dir / "four_rooms_navigation_dqn.pt"),
    ]
    flat_command = [
        sys.executable, str(ROOT / "scripts/train_flat_dqn.py"),
        *common,
        "--episodes", str(args.flat_episodes),
        "--goal_change_step", str(args.goal_change_step),
        "--seed", str(args.seed),
        "--device", "cuda:0",
        "--checkpoint", str(checkpoint_dir / "flat_dqn.pt"),
    ]

    print(f"Starting traversal training on physical GPU {gpu_ids[0]}")
    traversal = subprocess.Popen(traversal_command, cwd=ROOT, env=_child_environment(gpu_ids[0]))
    print(f"Starting flat training on physical GPU {gpu_ids[1]}")
    flat = subprocess.Popen(flat_command, cwd=ROOT, env=_child_environment(gpu_ids[1]))

    traversal_status = traversal.wait()
    flat_status = flat.wait()
    if traversal_status or flat_status:
        raise SystemExit(
            f"Training failed (traversal exit={traversal_status}, flat exit={flat_status})"
        )
    print("Both training jobs completed successfully.")


if __name__ == "__main__":
    main()
