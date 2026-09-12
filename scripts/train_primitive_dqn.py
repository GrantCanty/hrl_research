#!/usr/bin/env python3
"""Train static primitive DQNs used by learned NavigateTo options.

Each model learns primitive actions conditioned on a fixed target colour:
``Q(state, target_colour, action)``.  A single checkpoint therefore supports
all four ``NavigateTo(colour)`` options.  The checkpoints differ in their
doorway inputs, reward shaping, and optional oracle-action auxiliary loss.

By default this launcher uses CUDA GPUs 0 and 1 when available, otherwise one
worker on Apple MPS, and finally CPU as a fallback:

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
from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS


EXPERIMENTS = (
    ("none", "manhattan", 0.0),
    ("none", "bfs_action_oracle", 0.0),
    ("doors_all4", "manhattan", 0.0),
    ("doors_all4", "bfs_action_oracle", 0.0),
    ("doors_correct", "manhattan", 0.0),
    # Indices 5 and 6 form the controlled BFS auxiliary-loss comparison.
    ("doors_correct", "bfs_action_oracle", 0.0),
    ("doors_correct", "bfs_action_oracle", 0.01),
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
    key_placement: str
    max_steps: int
    seed: int
    learning_rate: float
    gamma: float
    hidden_dim: int
    decay_fraction: float
    auxiliary_oracle_loss_weight: float
    auxiliary_margin: float
    auxiliary_gate_epsilon: float | None
    present_keys_min: int
    interrupted_start_fraction: float
    min_epsilon: float
    replay_capacity: int
    replay_warmup: int
    successful_replay_fraction: float
    train_frequency: int
    target_update_interval: int
    target_update_tau: float
    evaluation_interval: int
    evaluation_episodes: int
    evaluation_seed: int
    consecutive_turn_penalty: float = 0.03
    include_previous_action: bool = True
    report_clean_evaluation: bool = True
    dueling: bool = False
    checkpoint_path: str = ""

    @property
    def name(self) -> str:
        return Path(self.checkpoint_path).stem


def _run_training_job(config_dict: dict[str, Any], device: str) -> dict[str, Any]:
    """Spawn-safe worker that trains one static primitive DQN."""
    config = PrimitiveDQNConfig(**config_dict)
    print(
        f"[worker on {device}] Starting condition {config.index}: "
        f"features={config.feature_strategy}, reward={config.reward_shaping_strategy}, "
        f"aux_weight={config.auxiliary_oracle_loss_weight}, "
        f"turn_penalty={config.consecutive_turn_penalty}, "
        f"prev_action={config.include_previous_action} -> {config.checkpoint_path}",
        flush=True,
    )
    started_at = time.time()

    def progress(
        episode: int,
        success: float,
        losses: dict[str, float | int | None],
    ) -> None:
        epsilon = max(
            config.min_epsilon,
            1.0 - (episode - 1) / (config.episodes * config.decay_fraction),
        )
        def format_loss(value: float | int | None) -> str:
            return f"{float(value):.6f}" if value is not None else "N/A"

        print(
            f"[{config.name}] episode {episode:5d}/{config.episodes} | "
            f"recent success {success:.1%} | epsilon {epsilon:.2f} | "
            f"mean total loss {format_loss(losses['mean_total_loss'])} | "
            f"TD {format_loss(losses['mean_td_loss'])} | "
            f"aux raw {format_loss(losses['mean_auxiliary_loss'])} | "
            f"aux weighted {format_loss(losses['mean_weighted_auxiliary_loss'])} | "
            f"aux {'on' if losses.get('auxiliary_active', True) else 'gated off'}",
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
        saved_labels = []
        if is_best:
            saved_labels.append("saved best success-ranked")
        if evaluation.get("is_best_oracle"):
            saved_labels.append("saved best oracle")
        saved = f" | {', '.join(saved_labels)}" if saved_labels else ""
        lines = [
            f"[{config.name}] greedy evaluation at episode {episode:5d} | "
            f"updates {int(evaluation['training_updates']):,} | "
            f"epsilon 0.00 | validation success {success:.1%} | "
            f"avg successful steps {steps(evaluation['mean_steps_on_success'])}{saved}"
        ]
        clean = evaluation.get("clean_evaluation")
        if clean is not None:
            lines.append(
                "    clean control      | all keys present, reset start | "
                f"validation success {percentage(clean['success_rate'])} | "
                f"avg successful steps {steps(clean['mean_steps_on_success'])} | "
                f"oracle-optimal actions {percentage(clean['oracle_action_agreement_rate'])}"
            )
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
        def number(value: object) -> str:
            return "N/A" if value is None else f"{float(value):+.3f}"

        lines.append(
            "    Q diagnostics      | "
            f"valid mean {number(diagnostics['valid_q_mean'])} | "
            f"abs max {number(diagnostics['valid_q_abs_max'])} | "
            f"chosen margin {number(diagnostics['chosen_q_margin_mean'])} | "
            f"forward-v-turn {number(diagnostics['forward_vs_turn_q_margin_mean'])} | "
            f"oracle margin {number(diagnostics['oracle_q_margin_mean'])} "
            f"({percentage(diagnostics['oracle_q_margin_positive_rate'])} positive)"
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
        key_placement=config.key_placement,
        episodes=config.episodes,
        max_steps=config.max_steps,
        seed=config.seed,
        feature_strategy=config.feature_strategy,
        reward_shaping_strategy=config.reward_shaping_strategy,
        decay_fraction=config.decay_fraction,
        hidden_dim=config.hidden_dim,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        auxiliary_oracle_loss_weight=config.auxiliary_oracle_loss_weight,
        auxiliary_margin=config.auxiliary_margin,
        auxiliary_gate_epsilon=config.auxiliary_gate_epsilon,
        present_keys_min=config.present_keys_min,
        interrupted_start_fraction=config.interrupted_start_fraction,
        min_epsilon=config.min_epsilon,
        replay_capacity=config.replay_capacity,
        replay_warmup=config.replay_warmup,
        successful_replay_fraction=config.successful_replay_fraction,
        train_frequency=config.train_frequency,
        target_update_interval=config.target_update_interval,
        target_update_tau=config.target_update_tau,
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
        consecutive_turn_penalty=config.consecutive_turn_penalty,
        include_previous_action=config.include_previous_action,
        report_clean_evaluation=config.report_clean_evaluation,
        dueling=config.dueling,
    )

    elapsed_seconds = round(time.time() - started_at, 2)
    print(
        f"<-- Completed primitive DQN [index {config.index}] "
        f"features={config.feature_strategy}, reward={config.reward_shaping_strategy}, "
        f"aux_oracle_weight={config.auxiliary_oracle_loss_weight:g} "
        f"in {elapsed_seconds:.1f}s",
        flush=True,
    )
    return {
        "index": config.index,
        "name": config.name,
        "feature_strategy": config.feature_strategy,
        "reward_shaping_strategy": config.reward_shaping_strategy,
        "auxiliary_oracle_loss_weight": config.auxiliary_oracle_loss_weight,
        "auxiliary_gate_epsilon": config.auxiliary_gate_epsilon,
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
    parser.add_argument(
        "--mps_workers",
        type=int,
        default=1,
        help="Parallel workers sharing the Apple MPS device (default: 1).",
    )
    parser.add_argument("--episodes", type=int, default=5_000)
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--num_keys", type=int, default=6)
    parser.add_argument("--layout", choices=("open", "four_rooms"), default="four_rooms")
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help=(
            "'uniform' scatters every key over the free interior cells; "
            "'rooms' reproduces the old one-key-per-room layout (max 4 keys)."
        ),
    )
    parser.add_argument("--max_steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--hidden_dim", type=int, choices=(128, 256, 512), default=256)
    parser.add_argument("--decay_fraction", type=float, default=0.7)
    parser.add_argument("--min_epsilon", type=float, default=0.30)
    parser.add_argument("--replay_capacity", type=int, default=250_000)
    parser.add_argument("--replay_warmup", type=int, default=5_000)
    parser.add_argument("--successful_replay_fraction", type=float, default=0.0)
    parser.add_argument("--train_frequency", type=int, default=4)
    parser.add_argument("--target_update_interval", type=int, default=2_000)
    parser.add_argument(
        "--target_update_tau",
        type=float,
        default=0.005,
        help=(
            "Polyak target coefficient applied after every optimizer update. "
            "Set to 0 to use --target_update_interval hard copies."
        ),
    )
    parser.add_argument("--evaluation_interval", type=int, default=500)
    parser.add_argument("--evaluation_episodes", type=int, default=100)
    parser.add_argument(
        "--evaluation_seed", type=int, default=100_000,
        help="First fixed validation seed used by every greedy evaluation.",
    )
    parser.add_argument("--checkpoint_dir", default="checkpoints/primitive_dqns")
    parser.add_argument("--output_results", default="results/primitive_dqn_results.json")
    parser.add_argument(
        "--auxiliary_oracle_loss_weight",
        type=float,
        default=0.01,
        help=(
            "Override the auxiliary oracle loss weight for conditions with auxiliary loss (e.g. index 6). "
            "Defaults to the table value (0.01 for index 6)."
        ),
    )
    parser.add_argument(
        "--auxiliary_margin",
        type=float,
        default=0.1,
        help=(
            "Q-value margin an oracle-optimal action must hold over every "
            "non-optimal one in the auxiliary ranking loss. 0.1 is the "
            "historical value and leaves the top actions nearly tied; 0.3 is "
            "recommended for new runs."
        ),
    )
    parser.add_argument(
        "--auxiliary_gate_epsilon", type=float, default=0.3,
        help="Apply the auxiliary ranking loss only while epsilon <= this value "
             "(the schedule floors at min_epsilon, so 0.3 opens the gate at the floor). "
             "Negative disables the gate.",
    )
    parser.add_argument(
        "--present_keys_min",
        type=int,
        default=1,
        help=(
            "Fewest keys left on the floor after the per-episode random "
            "deletion of non-target keys; the count is uniform in "
            "[present_keys_min, num_keys] (default: 1)."
        ),
    )
    parser.add_argument(
        "--interrupted_start_fraction",
        type=float,
        default=0.3,
        help=(
            "Fraction of episodes that begin from a greedy rollout toward a "
            "different key, so the policy is fitted on the mid-trajectory "
            "states an option is really launched from (default: 0.3)."
        ),
    )
    parser.add_argument(
        "--no_clean_validation",
        dest="report_clean_evaluation",
        action="store_false",
        default=True,
        help=(
            "Skip the extra all-keys / reset-start validation reported "
            "alongside the deployment-distribution one."
        ),
    )
    parser.add_argument(
        "--consecutive_turn_penalty",
        type=float,
        default=0.03,
        help="Penalty applied when two turns are taken consecutively (default: 0.03).",
    )
    parser.add_argument(
        "--no_previous_action",
        action="store_true",
        help="Disable previous action history in state representation.",
    )
    parser.add_argument(
        "--indices",
        default=None,
        help=(
            "Comma-separated condition index numbers to run, e.g. 1,5. "
            "Use --indices 5,6 for the controlled BFS auxiliary-loss comparison."
        ),
    )
    parser.add_argument(
        "--dueling",
        action="store_true",
        help="Use Dueling Q-Network architecture (Wang et al., 2016).",
    )
    parser.add_argument("--dry_run", action="store_true", help="Train each model for 10 episodes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    episodes = 10 if args.dry_run else args.episodes
    lr_label = f"{args.learning_rate:.0e}".replace("-0", "-")
    decay_label = f"decay{args.decay_fraction:g}"
    duel_label = "_dueling" if args.dueling else ""
    configs = [
        PrimitiveDQNConfig(
            index=index,
            feature_strategy=feature_strategy,
            reward_shaping_strategy=reward_shaping_strategy,
            episodes=episodes,
            grid_size=args.grid_size,
            num_keys=args.num_keys,
            layout=args.layout,
            key_placement=args.key_placement,
            max_steps=args.max_steps,
            seed=args.seed,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            hidden_dim=args.hidden_dim,
            decay_fraction=args.decay_fraction,
            auxiliary_oracle_loss_weight=(
                args.auxiliary_oracle_loss_weight
                if (args.auxiliary_oracle_loss_weight is not None and auxiliary_oracle_loss_weight > 0.0)
                else auxiliary_oracle_loss_weight
            ),
            auxiliary_margin=args.auxiliary_margin,
            auxiliary_gate_epsilon=(None if args.auxiliary_gate_epsilon < 0 else args.auxiliary_gate_epsilon),
            present_keys_min=args.present_keys_min,
            interrupted_start_fraction=args.interrupted_start_fraction,
            min_epsilon=args.min_epsilon,
            replay_capacity=args.replay_capacity,
            replay_warmup=args.replay_warmup,
            successful_replay_fraction=args.successful_replay_fraction,
            train_frequency=args.train_frequency,
            target_update_interval=args.target_update_interval,
            target_update_tau=args.target_update_tau,
            evaluation_interval=args.evaluation_interval,
            evaluation_episodes=args.evaluation_episodes,
            evaluation_seed=args.evaluation_seed,
            consecutive_turn_penalty=args.consecutive_turn_penalty,
            include_previous_action=not args.no_previous_action,
            report_clean_evaluation=args.report_clean_evaluation,
            dueling=args.dueling,
            checkpoint_path=str(
                Path(args.checkpoint_dir)
                / (
                    f"primitive_{feature_strategy}_reward_{reward_shaping_strategy}"
                    f"{duel_label}"
                    f"{'_auxoracle' + format(args.auxiliary_oracle_loss_weight if (args.auxiliary_oracle_loss_weight is not None and auxiliary_oracle_loss_weight > 0.0) else auxiliary_oracle_loss_weight, 'g') if (args.auxiliary_oracle_loss_weight if (args.auxiliary_oracle_loss_weight is not None and auxiliary_oracle_loss_weight > 0.0) else auxiliary_oracle_loss_weight) else ''}_"
                    f"lr{lr_label}_h{args.hidden_dim}_{decay_label}_"
                    f"g{args.gamma:g}_tau{args.target_update_tau:g}.pt"
                )
            ),
        )
        for index, (
            feature_strategy,
            reward_shaping_strategy,
            auxiliary_oracle_loss_weight,
        ) in enumerate(EXPERIMENTS)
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
    mps_available = (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )
    if cuda_available and gpu_ids:
        devices = [f"cuda:{gpu}" for gpu in gpu_ids]
        workers = min(len(configs), len(gpu_ids) * args.workers_per_gpu)
        accelerator = "CUDA"
    elif mps_available:
        if args.mps_workers <= 0:
            raise SystemExit("--mps_workers must be positive")
        devices = ["mps"]
        workers = min(len(configs), args.mps_workers)
        accelerator = "Apple MPS"
    else:
        print("[INFO] CUDA and Apple MPS are unavailable; running on CPU.")
        devices = ["cpu"]
        workers = min(len(configs), 4)
        accelerator = "CPU"

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_results).parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Training static goal-conditioned primitive DQNs")
    print("Feature/reward conditions:")
    for index, (
        feature_strategy,
        reward_shaping_strategy,
        auxiliary_oracle_loss_weight,
    ) in enumerate(EXPERIMENTS):
        selected = " [selected]" if any(config.index == index for config in configs) else ""
        print(
            f"  {index}: features={feature_strategy}, reward={reward_shaping_strategy}, "
            f"aux_oracle_weight={auxiliary_oracle_loss_weight:g}{selected}"
        )
    print(f"Episodes per model: {episodes}")
    print(
        f"Network: h{args.hidden_dim}, lr={args.learning_rate:g}, "
        f"gamma={args.gamma:g}, decay={args.decay_fraction:g}"
    )
    print(
        f"Stabilization: epsilon floor={args.min_epsilon:g}, "
        f"replay={args.replay_capacity:,}, warmup={args.replay_warmup:,}, "
        f"successful replay={args.successful_replay_fraction:.0%}, "
        f"train every {args.train_frequency} accepted transitions, "
        + (
            f"Polyak target tau={args.target_update_tau:g} every update"
            if args.target_update_tau > 0.0
            else f"hard target every {args.target_update_interval} updates"
        )
    )
    print(
        f"Environment: {args.num_keys} keys, {args.key_placement} placement, "
        f"{args.grid_size}x{args.grid_size} {args.layout}"
    )
    print(
        f"Episode distribution: keys on the floor uniform in "
        f"[{args.present_keys_min}, {args.num_keys}], interrupted starts "
        f"{args.interrupted_start_fraction:.0%}, auxiliary margin "
        f"{args.auxiliary_margin:g}"
    )
    print(
        f"Greedy evaluation: {args.evaluation_episodes} validation episodes every "
        f"{args.evaluation_interval} training episodes"
        + (
            " (plus an all-keys / reset-start control)"
            if args.report_clean_evaluation else ""
        )
    )
    print(f"Accelerator: {accelerator}")
    print(f"Parallel workers: {workers}")
    print(f"Training devices: {', '.join(devices)}")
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
