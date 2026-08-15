#!/usr/bin/env python3
"""Train the four static primitive DQNs used by learned NavigateTo options.

Each model learns primitive actions conditioned on a fixed target colour:
``Q(state, target_colour, action)``.  A single checkpoint therefore supports
all four ``NavigateTo(colour)`` options.  The four checkpoints differ only in
their reward-shaping condition and are trained on stationary-target episodes.

By default this launcher runs two jobs on each of GPUs 0 and 1:

    python scripts/train_primitive_dqn.py --gpus 0,1
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
import traceback
from typing import Any

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from hrl_termination.agents.train_navigation import train_navigation_dqn


SHAPING_STRATEGIES = ("no_change", "bfs", "doors_all4", "doors_correct")


@dataclass
class PrimitiveDQNConfig:
    index: int
    shaping_strategy: str
    episodes: int
    grid_size: int
    num_keys: int
    layout: str
    max_steps: int
    seed: int
    learning_rate: float
    hidden_dim: int
    decay_fraction: float
    checkpoint_path: str

    @property
    def name(self) -> str:
        return Path(self.checkpoint_path).stem


def _run_training_job(config_dict: dict[str, Any], device: str) -> dict[str, Any]:
    """Spawn-safe worker that trains one static primitive DQN."""
    config = PrimitiveDQNConfig(**config_dict)
    started_at = time.time()

    print(
        f"--> Starting primitive DQN [index {config.index}] "
        f"{config.shaping_strategy} on {device}",
        flush=True,
    )

    def progress(episode: int, success: float, loss: float | None) -> None:
        epsilon = max(
            0.05,
            1.0 - (episode - 1) / (config.episodes * config.decay_fraction),
        )
        loss_text = f"{loss:.6f}" if loss is not None else "N/A"
        print(
            f"[{config.name}] episode {episode:5d}/{config.episodes} | "
            f"recent success {success:.1%} | epsilon {epsilon:.2f} | loss {loss_text}",
            flush=True,
        )

    agent = train_navigation_dqn(
        grid_size=config.grid_size,
        num_keys=config.num_keys,
        layout=config.layout,
        episodes=config.episodes,
        max_steps=config.max_steps,
        seed=config.seed,
        shaping_strategy=config.shaping_strategy,
        decay_fraction=config.decay_fraction,
        hidden_dim=config.hidden_dim,
        learning_rate=config.learning_rate,
        checkpoint_path=config.checkpoint_path,
        device=device,
        progress=progress,
        checkpoint_metadata={
            "training_role": "static_goal_conditioned_primitive_navigation",
            "primitive_dqn_config": config_dict,
            "device": device,
        },
    )

    elapsed_seconds = round(time.time() - started_at, 2)
    print(
        f"<-- Completed primitive DQN [index {config.index}] "
        f"{config.shaping_strategy} in {elapsed_seconds:.1f}s",
        flush=True,
    )
    return {
        "index": config.index,
        "name": config.name,
        "shaping_strategy": config.shaping_strategy,
        "device": device,
        "config": config_dict,
        "metrics": agent.training_metrics,
        "elapsed_seconds": elapsed_seconds,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one static primitive DQN for each reward-shaping condition."
    )
    parser.add_argument("--gpus", default="0,1", help="Comma-separated GPU IDs, e.g. 0,1")
    parser.add_argument("--workers_per_gpu", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=25_000)
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--num_keys", type=int, default=4)
    parser.add_argument("--layout", choices=("open", "four_rooms"), default="four_rooms")
    parser.add_argument("--max_steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--hidden_dim", type=int, choices=(128, 256, 512), default=256)
    parser.add_argument("--decay_fraction", type=float, default=0.7)
    parser.add_argument("--checkpoint_dir", default="checkpoints/primitive_dqns")
    parser.add_argument("--output_results", default="results/primitive_dqn_results.json")
    parser.add_argument("--dry_run", action="store_true", help="Train each model for 10 episodes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    episodes = 10 if args.dry_run else args.episodes
    lr_label = f"{args.learning_rate:.0e}".replace("-0", "-")
    decay_label = f"decay{args.decay_fraction:g}"
    configs = [
        PrimitiveDQNConfig(
            index=index,
            shaping_strategy=strategy,
            episodes=episodes,
            grid_size=args.grid_size,
            num_keys=args.num_keys,
            layout=args.layout,
            max_steps=args.max_steps,
            seed=args.seed,
            learning_rate=args.learning_rate,
            hidden_dim=args.hidden_dim,
            decay_fraction=args.decay_fraction,
            checkpoint_path=str(
                Path(args.checkpoint_dir)
                / f"primitive_{strategy}_lr{lr_label}_h{args.hidden_dim}_{decay_label}.pt"
            ),
        )
        for index, strategy in enumerate(SHAPING_STRATEGIES)
    ]

    import torch

    gpu_ids = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    cuda_available = torch.cuda.is_available()
    if cuda_available and gpu_ids:
        devices = [
            f"cuda:{gpu}"
            for gpu in gpu_ids
            for _ in range(args.workers_per_gpu)
        ]
    else:
        if not cuda_available:
            print("[INFO] CUDA is unavailable; running the primitive DQNs on CPU.")
        devices = ["cpu"] * min(len(configs), 4)
    workers = min(len(configs), len(devices))

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_results).parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Training four static goal-conditioned primitive DQNs")
    print(f"Shaping conditions: {', '.join(SHAPING_STRATEGIES)}")
    print(f"Episodes per model: {episodes}")
    print(f"Network: h{args.hidden_dim}, lr={args.learning_rate:g}, decay={args.decay_fraction:g}")
    print(f"Parallel workers: {workers} ({args.workers_per_gpu} per requested GPU)")
    print(f"Devices: {', '.join(devices[:workers])}")
    print(f"Checkpoint directory: {args.checkpoint_dir}")
    print("=" * 80)

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    started_at = time.time()

    # CUDA cannot be inherited through fork after the parent probes it.
    # Spawn gives each worker a clean interpreter and CUDA context.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
    ) as executor:
        futures = {
            executor.submit(_run_training_job, asdict(config), devices[index % len(devices)]): config
            for index, config in enumerate(configs)
        }
        for future in as_completed(futures):
            config = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f"[PROGRESS] Completed {len(results)}/{len(configs)} primitive DQNs.")
            except Exception as exc:
                failures.append({
                    "index": config.index,
                    "shaping_strategy": config.shaping_strategy,
                    "config": asdict(config),
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                })
                print(
                    f"[ERROR] Primitive DQN [index {config.index}] "
                    f"{config.shaping_strategy} failed: {exc}",
                    file=sys.stderr,
                )

    summary = {
        "requested_models": len(configs),
        "completed_models": len(results),
        "failed_models": len(failures),
        "total_elapsed_seconds": round(time.time() - started_at, 2),
        "results": sorted(results, key=lambda result: result["index"]),
        "failures": sorted(failures, key=lambda failure: failure["index"]),
    }
    with open(args.output_results, "w") as handle:
        json.dump(summary, handle, indent=2)

    print("=" * 80)
    print(
        f"Primitive DQN training finished: {summary['completed_models']} completed, "
        f"{summary['failed_models']} failed."
    )
    print(f"Results saved to {args.output_results}")
    print("=" * 80)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
