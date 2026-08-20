#!/usr/bin/env python3
"""Train six static primitive DQNs used by learned NavigateTo options.

Each model learns primitive actions conditioned on a fixed target colour:
``Q(state, target_colour, action)``.  A single checkpoint therefore supports
all four ``NavigateTo(colour)`` options.  The six checkpoints differ in their
doorway input features and target-distance reward shaping.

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


EXPERIMENTS = (
    ("none", "manhattan"),
    ("none", "bfs_action_oracle"),
    ("doors_all4", "manhattan"),
    ("doors_all4", "bfs_action_oracle"),
    ("doors_correct", "manhattan"),
    ("doors_correct", "bfs_action_oracle"),
)


@dataclass
class PrimitiveDQNConfig:
    index: int
    feature_strategy: str
    reward_shaping_strategy: str
    episodes: int
    grid_size: int
    num_keys: int
    layout: str
    max_steps: int
    seed: int
    learning_rate: float
    hidden_dim: int
    decay_fraction: float
    evaluation_interval: int
    evaluation_episodes: int
    evaluation_seed: int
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
        f"features={config.feature_strategy}, reward={config.reward_shaping_strategy} on {device}",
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
            f"recent success {success:.1%} | epsilon {epsilon:.2f} | "
            f"mean loss {loss_text}",
            flush=True,
        )

    def evaluation_progress(
        episode: int, evaluation: dict[str, object], is_best: bool
    ) -> None:
        def percentage(value: object) -> str:
            return "N/A" if value is None else f"{float(value):.1%}"

        def steps(value: object) -> str:
            return "N/A" if value is None else f"{float(value):.1f}"

        success = float(evaluation["success_rate"])
        saved = " | saved new best" if is_best else ""
        lines = [
            f"[{config.name}] greedy evaluation at episode {episode:5d} | "
            f"epsilon 0.00 | validation success {success:.1%} | "
            f"avg successful steps {steps(evaluation['mean_steps_on_success'])}{saved}"
        ]
        by_relation = evaluation["by_target_relation"]
        for relation in ("same_room", "adjacent_room", "diagonal_room", "doorway_start"):
            group = by_relation[relation]
            lines.append(
                f"    {relation:14s} success {percentage(group['success_rate']):>6s} "
                f"({group['successes']}/{group['episodes']}) | "
                f"avg successful steps {steps(group['mean_steps_on_success'])}"
            )
        diagnostics = evaluation["diagnostics"]
        lines.append(
            "    policy diagnostics | "
            f"oracle-optimal actions {percentage(diagnostics['oracle_action_agreement_rate'])} | "
            f"invalid actions {percentage(diagnostics['invalid_action_rate'])} | "
            f"repeated states {percentage(diagnostics['repeated_state_rate'])}"
        )
        action_counts = diagnostics["action_counts"]
        action_total = sum(action_counts.values())
        lines.append(
            "    greedy action mix  | "
            + " | ".join(
                f"{action}={count / action_total:.1%}"
                for action, count in action_counts.items()
            )
        )
        for heading, key in (
            ("start-room success ", "by_start_room"),
            ("target-room success", "by_target_room"),
        ):
            groups = evaluation[key]
            room_parts = [
                f"{room}={percentage(group['success_rate'])}({group['successes']}/{group['episodes']})"
                for room, group in groups.items()
                if group["episodes"]
            ]
            lines.append(f"    {heading} | " + " | ".join(room_parts))
        print("\n".join(lines), flush=True)

    agent = train_navigation_dqn(
        grid_size=config.grid_size,
        num_keys=config.num_keys,
        layout=config.layout,
        episodes=config.episodes,
        max_steps=config.max_steps,
        seed=config.seed,
        feature_strategy=config.feature_strategy,
        reward_shaping_strategy=config.reward_shaping_strategy,
        decay_fraction=config.decay_fraction,
        hidden_dim=config.hidden_dim,
        learning_rate=config.learning_rate,
        evaluation_interval=config.evaluation_interval,
        evaluation_episodes=config.evaluation_episodes,
        evaluation_seed=config.evaluation_seed,
        checkpoint_path=config.checkpoint_path,
        device=device,
        progress=progress,
        evaluation_progress=evaluation_progress,
        checkpoint_metadata={
            "training_role": "static_goal_conditioned_primitive_navigation",
            "primitive_dqn_config": config_dict,
            "device": device,
        },
    )

    elapsed_seconds = round(time.time() - started_at, 2)
    print(
        f"<-- Completed primitive DQN [index {config.index}] "
        f"features={config.feature_strategy}, reward={config.reward_shaping_strategy} "
        f"in {elapsed_seconds:.1f}s",
        flush=True,
    )
    return {
        "index": config.index,
        "name": config.name,
        "feature_strategy": config.feature_strategy,
        "reward_shaping_strategy": config.reward_shaping_strategy,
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
    parser.add_argument("--evaluation_interval", type=int, default=500)
    parser.add_argument("--evaluation_episodes", type=int, default=100)
    parser.add_argument(
        "--evaluation_seed", type=int, default=100_000,
        help="First fixed validation seed used by every greedy evaluation.",
    )
    parser.add_argument("--checkpoint_dir", default="checkpoints/primitive_dqns")
    parser.add_argument("--output_results", default="results/primitive_dqn_results.json")
    parser.add_argument(
        "--indices",
        default=None,
        help=(
            "Comma-separated condition index numbers to run, e.g. 1,5. "
            "Omit to run all six conditions."
        ),
    )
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
            feature_strategy=feature_strategy,
            reward_shaping_strategy=reward_shaping_strategy,
            episodes=episodes,
            grid_size=args.grid_size,
            num_keys=args.num_keys,
            layout=args.layout,
            max_steps=args.max_steps,
            seed=args.seed,
            learning_rate=args.learning_rate,
            hidden_dim=args.hidden_dim,
            decay_fraction=args.decay_fraction,
            evaluation_interval=args.evaluation_interval,
            evaluation_episodes=args.evaluation_episodes,
            evaluation_seed=args.evaluation_seed,
            checkpoint_path=str(
                Path(args.checkpoint_dir)
                / (
                    f"primitive_{feature_strategy}_reward_{reward_shaping_strategy}_"
                    f"lr{lr_label}_h{args.hidden_dim}_{decay_label}.pt"
                )
            ),
        )
        for index, (feature_strategy, reward_shaping_strategy) in enumerate(EXPERIMENTS)
    ]
    if args.indices is not None:
        try:
            requested_indices = {int(value.strip()) for value in args.indices.split(",") if value.strip()}
        except ValueError as exc:
            raise SystemExit("--indices must be comma-separated integers, e.g. --indices 1,5") from exc
        valid_indices = set(range(len(EXPERIMENTS)))
        unknown_indices = sorted(requested_indices - valid_indices)
        if unknown_indices:
            raise SystemExit(
                f"Unknown condition index number(s): {unknown_indices}. "
                f"Valid numbers are 0 through {len(EXPERIMENTS) - 1}."
            )
        if not requested_indices:
            raise SystemExit("--indices did not contain any condition index numbers.")
        configs = [config for config in configs if config.index in requested_indices]

    import torch

    gpu_ids = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    cuda_available = torch.cuda.is_available()
    if cuda_available and gpu_ids:
        devices = [f"cuda:{gpu}" for gpu in gpu_ids]
        workers = min(len(configs), len(gpu_ids) * args.workers_per_gpu)
    else:
        if not cuda_available:
            print("[INFO] CUDA is unavailable; running the primitive DQNs on CPU.")
        devices = ["cpu"]
        workers = min(len(configs), 4)

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_results).parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Training static goal-conditioned primitive DQNs")
    print("Feature/reward conditions:")
    for index, (feature_strategy, reward_shaping_strategy) in enumerate(EXPERIMENTS):
        selected = " [selected]" if any(config.index == index for config in configs) else ""
        print(f"  {index}: features={feature_strategy}, reward={reward_shaping_strategy}{selected}")
    print(f"Episodes per model: {episodes}")
    print(f"Network: h{args.hidden_dim}, lr={args.learning_rate:g}, decay={args.decay_fraction:g}")
    print(
        f"Greedy evaluation: {args.evaluation_episodes} validation episodes every "
        f"{args.evaluation_interval} training episodes"
    )
    print(f"Parallel workers: {workers} ({args.workers_per_gpu} per requested GPU)")
    print(f"Requested GPUs: {', '.join(devices)}")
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
                    "feature_strategy": config.feature_strategy,
                    "reward_shaping_strategy": config.reward_shaping_strategy,
                    "config": asdict(config),
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                })
                print(
                    f"[ERROR] Primitive DQN [index {config.index}] "
                    f"features={config.feature_strategy}, reward={config.reward_shaping_strategy} "
                    f"failed: {exc}",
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
