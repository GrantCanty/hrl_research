#!/usr/bin/env python3
"""
Master runner for the full RL training grid.

Configurations (12 agent variants x 2 learning rates x 3 hidden dims x 2 decay rates = 144 runs):
  Agent variants:
    1-6.  flat: every doorway feature / reward-shaping combination
    7-12. nav:  every doorway feature / reward-shaping combination

  Hyperparameters:
    Learning rates: [3e-4, 5e-4]
    Hidden dimensions: [128, 256, 512]
    Decay fractions: [0.7, 0.3] (0.7 = original, 0.3 = 30% shorter)

Usage:
    python scripts/train_all_experiments.py --gpus 0,1 --episodes 25000
    python scripts/train_all_experiments.py --dry_run
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Dict, List

# Add project root to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from hrl_termination.agents.train_flat_dqn import train_flat_dqn
from hrl_termination.agents.train_navigation import train_navigation_dqn


AGENT_TYPES = ["flat", "nav"]
EXPERIMENT_VARIANTS = [
    ("none", "manhattan"),
    ("none", "bfs_action_oracle"),
    ("doors_all4", "manhattan"),
    ("doors_all4", "bfs_action_oracle"),
    ("doors_correct", "manhattan"),
    ("doors_correct", "bfs_action_oracle"),
]
LEARNING_RATES = [3e-4, 5e-4]
HIDDEN_DIMS = [128, 256, 512]
DECAY_FRACTIONS = [0.7, 0.3]


@dataclass
class ExperimentConfig:
    index: int
    name: str
    agent_type: str
    feature_strategy: str
    reward_shaping_strategy: str
    learning_rate: float
    hidden_dim: int
    decay_fraction: float
    episodes: int
    grid_size: int
    layout: str
    max_steps: int
    seed: int
    checkpoint_path: str


def generate_experiment_grid(
    episodes: int = 25000,
    grid_size: int = 13,
    layout: str = "four_rooms",
    max_steps: int = 150,
    base_seed: int = 42,
    checkpoint_dir: str = "checkpoints/sweep_grid",
) -> List[ExperimentConfig]:
    """Generate every agent, feature, reward, and hyperparameter combination."""
    configs: List[ExperimentConfig] = []
    for agent_type in AGENT_TYPES:
        for feature, reward_shaping in EXPERIMENT_VARIANTS:
            for lr in LEARNING_RATES:
                for h_dim in HIDDEN_DIMS:
                    for decay in DECAY_FRACTIONS:
                        lr_str = f"{lr:.0e}".replace("-0", "-")
                        decay_str = "orig0.7" if decay == 0.7 else "fast0.3"
                        name = (
                            f"{agent_type}_{feature}_reward_{reward_shaping}_"
                            f"lr{lr_str}_h{h_dim}_{decay_str}"
                        )
                        ckpt_path = str(Path(checkpoint_dir) / f"{name}.pt")

                        config = ExperimentConfig(
                            index=len(configs),
                            name=name,
                            agent_type=agent_type,
                            feature_strategy=feature,
                            reward_shaping_strategy=reward_shaping,
                            learning_rate=lr,
                            hidden_dim=h_dim,
                            decay_fraction=decay,
                            episodes=episodes,
                            grid_size=grid_size,
                            layout=layout,
                            max_steps=max_steps,
                            # Keep the random seed fixed across the complete
                            # grid.  This makes strategy and hyperparameter
                            # comparisons paired: every run sees the same
                            # initialization and deterministic episode/reset
                            # sequence for a given --seed value.
                            seed=base_seed,
                            checkpoint_path=ckpt_path,
                        )
                        configs.append(config)
    return configs


def _run_single_job(config_dict: Dict[str, Any], device: str) -> Dict[str, Any]:
    """Worker task to execute one training experiment."""
    config = ExperimentConfig(**config_dict)
    start_time = time.time()

    def _progress(
        ep: int,
        recent_success: float,
        loss: float | dict[str, float | int | None] | None,
    ) -> None:
        mean_loss = loss["mean_total_loss"] if isinstance(loss, dict) else loss
        loss_str = f"{mean_loss:.6f}" if mean_loss is not None else "N/A"
        epsilon_floor = 0.30 if config.agent_type == "nav" else 0.05
        eps = max(
            epsilon_floor,
            1.0 - (ep - 1) / (config.episodes * config.decay_fraction),
        )
        print(
            f"[{config.name}] episode {ep:5d}/{config.episodes} | "
            f"recent success {recent_success:.1%} | eps {eps:.2f} | loss {loss_str}",
            flush=True,
        )

    print(
        f"--> Starting experiment [index {config.index:02d}] "
        f"{config.name} on device {device}",
        flush=True,
    )

    if config.agent_type == "nav":
        agent = train_navigation_dqn(
            grid_size=config.grid_size,
            layout=config.layout,
            episodes=config.episodes,
            max_steps=config.max_steps,
            seed=config.seed,
            feature_strategy=config.feature_strategy,
            reward_shaping_strategy=config.reward_shaping_strategy,
            decay_fraction=config.decay_fraction,
            hidden_dim=config.hidden_dim,
            learning_rate=config.learning_rate,
            checkpoint_path=config.checkpoint_path,
            device=device,
            progress=_progress,
            checkpoint_metadata={"experiment_config": config_dict, "device": device},
        )
    else:
        agent = train_flat_dqn(
            grid_size=config.grid_size,
            layout=config.layout,
            episodes=config.episodes,
            max_steps=config.max_steps,
            seed=config.seed,
            feature_strategy=config.feature_strategy,
            reward_shaping_strategy=config.reward_shaping_strategy,
            decay_fraction=config.decay_fraction,
            hidden_dim=config.hidden_dim,
            learning_rate=config.learning_rate,
            checkpoint_path=config.checkpoint_path,
            device=device,
            progress=_progress,
            checkpoint_metadata={"experiment_config": config_dict, "device": device},
        )

    elapsed = time.time() - start_time
    print(
        f"<-- Completed experiment [index {config.index:02d}] "
        f"{config.name} in {elapsed:.1f}s",
        flush=True,
    )

    return {
        "index": config.index,
        "name": config.name,
        "device": device,
        # Keep common analysis columns at the result's top level while the
        # nested config preserves every parameter needed for reproduction.
        "agent_type": config.agent_type,
        "feature_strategy": config.feature_strategy,
        "reward_shaping_strategy": config.reward_shaping_strategy,
        "learning_rate": config.learning_rate,
        "hidden_dim": config.hidden_dim,
        "decay_fraction": config.decay_fraction,
        "checkpoint_path": config.checkpoint_path,
        "config": config_dict,
        "metrics": agent.training_metrics,
        "updates": agent.updates,
        "elapsed_seconds": round(elapsed, 2),
    }


def _write_summary(
    output_path: str | Path,
    *,
    total_grid_experiments: int,
    start_index: int,
    end_index: int,
    started_at: float,
    results: List[Dict[str, Any]],
    failures: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Atomically persist the current sweep state, including failed jobs."""
    summary = {
        "total_grid_experiments": total_grid_experiments,
        "selected_index_range": [start_index, end_index],
        "requested_experiments": end_index - start_index,
        "completed_experiments": len(results),
        "failed_experiments": len(failures),
        "total_elapsed_seconds": round(time.time() - started_at, 2),
        "results": sorted(results, key=lambda result: result["index"]),
        "failures": sorted(failures, key=lambda failure: failure["index"]),
    }
    path = Path(output_path)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with open(temporary_path, "w") as file:
        json.dump(summary, file, indent=2)
    os.replace(temporary_path, path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full feature/reward training grid across Flat and Navigation DQNs."
    )
    parser.add_argument("--gpus", default="0,1", help="Comma-separated GPU IDs, e.g. 0,1")
    parser.add_argument("--workers_per_gpu", type=int, default=2, help="Parallel workers per GPU")
    parser.add_argument("--parallel_all", action="store_true", help="Launch every selected training job simultaneously")
    parser.add_argument("--episodes", type=int, default=25000, help="Episodes per training run")
    parser.add_argument(
        "--start_index", type=int, default=0,
        help="Zero-based index of the first grid configuration to run.",
    )
    parser.add_argument(
        "--end_index", type=int,
        help="Exclusive zero-based end index; defaults to the end of the grid.",
    )
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--layout", default="four_rooms")
    parser.add_argument("--max_steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint_dir", default="checkpoints/sweep_grid")
    parser.add_argument("--output_results", default="results/grid_sweep_results.json")
    parser.add_argument("--dry_run", action="store_true", help="Run 10 episodes per job for validation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    episodes = 10 if args.dry_run else args.episodes

    all_configs = generate_experiment_grid(
        episodes=episodes,
        grid_size=args.grid_size,
        layout=args.layout,
        max_steps=args.max_steps,
        base_seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
    )
    end_index = len(all_configs) if args.end_index is None else args.end_index
    if not 0 <= args.start_index < end_index <= len(all_configs):
        raise ValueError(
            "Expected 0 <= --start_index < --end_index <= "
            f"{len(all_configs)}; got [{args.start_index}, {end_index})."
        )
    configs = all_configs[args.start_index:end_index]

    import torch

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    cuda_available = torch.cuda.is_available()
    if not cuda_available:
        print("[INFO] CUDA is not available on this machine. Running on CPU workers.")

    if args.parallel_all:
        total_workers = len(configs)
        if not cuda_available or not gpu_ids:
            devices = ["cpu"] * total_workers
        else:
            devices = [f"cuda:{gpu_ids[i % len(gpu_ids)]}" for i in range(total_workers)]
    else:
        if not cuda_available or not gpu_ids:
            devices = ["cpu"] * 4
        else:
            devices = [f"cuda:{gpu}" for gpu in gpu_ids for _ in range(args.workers_per_gpu)]
        total_workers = len(devices)

    print("=" * 80)
    print("Launching RL Training Grid")
    print(f"Full grid:         {len(all_configs)} experiments")
    print(f"Selected indices:  [{args.start_index}, {end_index})")
    print(f"Selected runs:     {len(configs)}")
    print(f"Episodes per run:  {episodes}")
    print(f"Parallel workers:  {total_workers}")
    print(f"CUDA Available:    {cuda_available}")
    print(f"Checkpoint dir:    {args.checkpoint_dir}")
    print("=" * 80)

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_results).parent.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    start_all = time.time()
    _write_summary(
        args.output_results,
        total_grid_experiments=len(all_configs),
        start_index=args.start_index,
        end_index=end_index,
        started_at=start_all,
        results=results,
        failures=failures,
    )

    # CUDA cannot be safely inherited through ``fork``.  In particular,
    # probing CUDA in this parent process before creating workers makes a
    # forked child fail with "Cannot re-initialize CUDA in forked subprocess".
    # ``spawn`` starts each training worker with a clean interpreter and CUDA
    # context.  It is also safe for CPU-only runs.
    with ProcessPoolExecutor(
        max_workers=total_workers,
        mp_context=mp.get_context("spawn"),
    ) as executor:
        futures: Dict[Any, ExperimentConfig] = {}
        for idx, config in enumerate(configs):
            device = devices[idx % total_workers]
            future = executor.submit(_run_single_job, asdict(config), device)
            futures[future] = config

        for future in as_completed(futures):
            config = futures[future]
            try:
                res = future.result()
                results.append(res)
                print(f"[PROGRESS] Completed {len(results)}/{len(configs)} experiments.")
            except Exception as exc:
                failure = {
                    "index": config.index,
                    "name": config.name,
                    "config": asdict(config),
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
                failures.append(failure)
                print(
                    f"[ERROR] Experiment [index {config.index:02d}] {config.name} "
                    f"failed with {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
            _write_summary(
                args.output_results,
                total_grid_experiments=len(all_configs),
                start_index=args.start_index,
                end_index=end_index,
                started_at=start_all,
                results=results,
                failures=failures,
            )

    summary = _write_summary(
        args.output_results,
        total_grid_experiments=len(all_configs),
        start_index=args.start_index,
        end_index=end_index,
        started_at=start_all,
        results=results,
        failures=failures,
    )

    print("=" * 80)
    print(
        f"Grid sweep finished in {summary['total_elapsed_seconds'] / 60:.2f} minutes: "
        f"{summary['completed_experiments']} completed, "
        f"{summary['failed_experiments']} failed."
    )
    print(f"Results saved to {args.output_results}")
    print("=" * 80)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
