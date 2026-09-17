#!/usr/bin/env python3
"""High-throughput multi-candidate hyperparameter sweep for primitive DQNs.

Runs multiple candidate agents with different hyperparameters concurrently inside
a SINGLE process on device (GPU / Apple MPS / CPU).

Methodological Integrity:
- Every candidate agent trains on STRICTLY ONE standard environment (DynamicGoalEnv).
  Rollout dynamics are 100% identical to canonical single-environment training,
  so no parallel/vectorized rollout defense is required.
- Running up to N candidate agents in a single process eliminates multi-process
  GPU driver context switching (the root cause of GPU slowdown in train_primitive_dqn.py).
- Memory-safe chunking via --max_concurrent (default 8) ensures replay buffers never
  exhaust system RAM even on large grids.

Anti-Collapse Stability Features Included:
1. Stratified per-goal replay buffers (ensuring all 6 targets get equal mini-batch representation).
2. Expanded replay capacity (500k default) to eliminate the 4k-episode buffer wrap-around and exploratory eviction.
3. Dueling Q-Network support (Wang et al., 2016) to decouple state distance from directional turn/forward advantages.
4. Smoothed Polyak target tracking (tau=0.0015) to prevent bootstrap divergence at gamma=0.95.

Usage:
    # Sweep gammas and learning rates (e.g. 4 gammas x 2 lrs = 8 candidate agents):
    python scripts/sweep_primitive_dqn.py \
        --sweep_gammas 0.90 0.93 0.95 0.97 \
        --sweep_lrs 3e-5 1e-4 \
        --episodes 5000

    # Run stability preset (directly testing the 4k collapse fix vs baseline):
    python scripts/sweep_primitive_dqn.py --sweep_preset stability --episodes 5000

    # Fast 20-episode dry run test:
    python scripts/sweep_primitive_dqn.py --dry_run
"""

from __future__ import annotations

import argparse
from collections import deque
import concurrent.futures
from dataclasses import asdict, dataclass
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hrl_termination.agents.episode_sampling import (
    interrupted_start,
    sample_present_keys,
)
from hrl_termination.agents.goal_conditioned_dqn import (
    NAVIGATION_ACTIONS,
    GoalConditionedDQN,
    Transition,
    valid_action_mask,
)
from hrl_termination.agents.navigation_evaluation import evaluate_navigation_policy
from hrl_termination.agents.shaping import (
    ActionDistanceOracle,
    STEP_PENALTY,
    compute_reward_shaping_distance,
    invalid_action_penalty,
    progress_reward,
)
from hrl_termination.agents.train_navigation import (
    _best_oracle_checkpoint_path,
    _evaluation_scores,
    _last_checkpoint_path,
)
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv, KEY_PLACEMENTS


# ==============================================================================
# Stratified Goal-Conditioned DQN
# ==============================================================================

class StratifiedGoalConditionedDQN(GoalConditionedDQN):
    """Goal-conditioned DQN with stratified per-goal replay memory.
    
    Maintains isolated deques per goal color so that easy targets do not
    over-index the replay buffer and starve the other 4-5 goals.
    """

    def __init__(
        self,
        goal_names: Sequence[str],
        grid_size: int,
        *args: Any,
        stratified_replay: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(goal_names, grid_size, *args, **kwargs)
        self.stratified_replay = stratified_replay
        per_goal_capacity = max(
            1000,
            int((self.replay_capacity * self.successful_replay_fraction) / max(1, len(goal_names)))
        )
        self.successful_by_goal: Dict[str, Deque[Transition]] = {
            g: deque(maxlen=per_goal_capacity) for g in goal_names
        }

    def retain_successful_episode_for_goal(
        self, goal: str, transitions: Sequence[Transition]
    ) -> None:
        if self.successful_replay_fraction <= 0.0:
            return
        if self.stratified_replay and goal in self.successful_by_goal:
            self.successful_by_goal[goal].extend(transitions)
        else:
            self.successful_replay.extend(transitions)

    def _sample_batch(self, batch_size: int) -> list[Transition]:
        if not self.stratified_replay:
            return super()._sample_batch(batch_size)

        successful_target = int(round(batch_size * self.successful_replay_fraction))
        active_goals = [g for g, buf in self.successful_by_goal.items() if len(buf) > 0]

        successful_samples: list[Transition] = []
        if successful_target > 0 and active_goals:
            per_goal_target = max(1, successful_target // len(active_goals))
            for g in active_goals:
                buf = self.successful_by_goal[g]
                count = min(per_goal_target, len(buf))
                successful_samples.extend(self.rng.sample(buf, count))

        general_needed = batch_size - len(successful_samples)
        general_count = min(general_needed, len(self.replay))
        batch = self.rng.sample(self.replay, general_count)
        batch.extend(successful_samples)

        if len(batch) < batch_size and len(self.replay) >= batch_size:
            extra = self.rng.sample(self.replay, batch_size - len(batch))
            batch.extend(extra)

        self.rng.shuffle(batch)
        return batch


# ==============================================================================
# Configuration Dataclass
# ==============================================================================

@dataclass
class CandidateConfig:
    experiment_name: str
    gamma: float = 0.95
    learning_rate: float = 1e-4
    min_epsilon: float = 0.25
    decay_fraction: float = 0.60
    replay_capacity: int = 500_000
    replay_warmup: int = 5_000
    successful_replay_fraction: float = 0.20
    stratified_replay: bool = True
    dueling: bool = False
    target_update_tau: float = 0.0015
    target_update_interval: int = 2_000
    train_frequency: int = 4
    batch_size: int = 128
    hidden_dim: int = 256
    consecutive_turn_penalty: float = 0.03
    include_previous_action: bool = True

    # Environment parameters (fixed across sweep)
    episodes: int = 5_000
    grid_size: int = 13
    num_keys: int = 6
    layout: str = "four_rooms"
    key_placement: str = "uniform"
    max_steps: int = 150
    present_keys_min: int = 1
    interrupted_start_fraction: float = 0.3
    reward_shaping_strategy: str = "bfs_action_oracle"
    feature_strategy: str = "doors_correct"
    auxiliary_oracle_loss_weight: float = 0.01
    auxiliary_margin: float = 0.1
    auxiliary_gate_epsilon: Optional[float] = 0.3

    # Evaluation
    evaluation_interval: int = 500
    evaluation_episodes: int = 100
    evaluation_seed: int = 100_000

    # Output
    seed: int = 42
    checkpoint_path: str = ""


# ==============================================================================
# Single-Environment Candidate Slot
# ==============================================================================

class CandidateSlot:
    """Holds one candidate agent and its strictly private single environment."""

    def __init__(self, config: CandidateConfig, device: str, slot_id: int) -> None:
        self.config = config
        self.device = device
        self.slot_id = slot_id

        self.env = DynamicGoalEnv(
            grid_size=config.grid_size,
            num_keys=config.num_keys,
            layout=config.layout,
            key_placement=config.key_placement,
            max_steps=config.max_steps,
            seed=config.seed + slot_id * 10_000,
        )
        self.goal_names = self.env.goal_colors

        self.agent = StratifiedGoalConditionedDQN(
            goal_names=self.goal_names,
            grid_size=config.grid_size,
            hidden_dim=config.hidden_dim,
            learning_rate=config.learning_rate,
            gamma=config.gamma,
            replay_capacity=config.replay_capacity,
            replay_warmup=config.replay_warmup,
            successful_replay_fraction=config.successful_replay_fraction,
            stratified_replay=config.stratified_replay,
            feature_strategy=config.feature_strategy,
            auxiliary_oracle_loss_weight=config.auxiliary_oracle_loss_weight,
            auxiliary_margin=config.auxiliary_margin,
            include_previous_action=config.include_previous_action,
            dueling=config.dueling,
            seed=config.seed + slot_id * 100,
            device=device,
        )
        self.agent.auxiliary_gate_epsilon = config.auxiliary_gate_epsilon

        self.rng = random.Random(config.seed + slot_id * 10_000)
        self.ep_seed_counter = config.seed + slot_id * 10_000

        # State tracking for this agent's single environment
        self.state: Dict[str, Any] = {}
        self.target: str = ""
        self.oracle: Optional[ActionDistanceOracle] = None
        self.distance: int = 0
        self.prev_action: Optional[int] = None
        self.episode_steps: int = 0
        self.episode_return: float = 0.0
        self.episode_env_return: float = 0.0
        self.episode_replay_transitions: List[Transition] = []
        self.episode_transition_signatures: set = set()

        # Training progress tracking
        self.episodes_completed: int = 0
        self.steps_collected: int = 0
        self.total_successes: int = 0
        self.recent_successes: Deque[float] = deque(maxlen=100)
        self.total_loss: float = 0.0
        self.loss_updates: int = 0
        self.accepted_transitions: int = 0

        # Evaluation & collapse tracking
        self.evaluation_history: List[Dict[str, Any]] = []
        self.best_score: Optional[Tuple[float, float, float]] = None
        self.best_oracle_score: Optional[Tuple[float, float, float]] = None
        self.min_eval_success_after_warmup: float = 1.0

        self.reset_env()

    def reset_env(self) -> None:
        self.ep_seed_counter += 1
        self.env.reset(seed=self.ep_seed_counter)

        target = self.rng.choice(self.goal_names)
        self.env.current_goal = target
        sample_present_keys(self.env, target, self.config.present_keys_min, self.rng)

        if (
            self.config.interrupted_start_fraction > 0.0
            and self.rng.random() < self.config.interrupted_start_fraction
        ):
            interrupted_start(self.env, self.agent, target, self.rng)

        state = self.env.get_grid_state()
        state["prev_action"] = None
        self.state = state
        self.target = target

        if self.config.reward_shaping_strategy == "bfs_action_oracle":
            self.oracle = ActionDistanceOracle(target)
            self.distance = self.oracle.distance(state)
        else:
            self.oracle = None
            self.distance = compute_reward_shaping_distance(
                state, target, self.config.reward_shaping_strategy, self.config.grid_size
            )

        self.episode_steps = 0
        self.prev_action = None
        self.episode_return = 0.0
        self.episode_env_return = 0.0
        self.episode_replay_transitions = []
        self.episode_transition_signatures = set()

    def close(self) -> None:
        self.env.close()


def format_evaluation_report(
    experiment_name: str,
    episode: int,
    evaluation: Dict[str, Any],
    is_best: bool,
    is_best_oracle: bool,
    training_updates: int,
) -> str:
    """Format full multi-line evaluation diagnostics identical to train_primitive_dqn."""
    def percentage(value: object) -> str:
        return "N/A" if value is None else f"{float(value):.1%}"

    def steps(value: object) -> str:
        return "N/A" if value is None else f"{float(value):.1f}"

    def number(value: object) -> str:
        return "N/A" if value is None else f"{float(value):+.3f}"

    success = float(evaluation.get("success_rate", 0.0))
    saved_labels = []
    if is_best:
        saved_labels.append("saved best success-ranked")
    if is_best_oracle:
        saved_labels.append("saved best oracle")
    saved = f" | {', '.join(saved_labels)}" if saved_labels else ""
    lines = [
        f"\n[{experiment_name}] greedy evaluation at episode {episode:5d} | "
        f"updates {training_updates:,} | "
        f"epsilon 0.00 | validation success {success:.1%} | "
        f"avg successful steps {steps(evaluation.get('mean_steps_on_success'))}{saved}"
    ]
    clean = evaluation.get("clean_evaluation")
    if clean is not None:
        lines.append(
            "    clean control      | all keys present, reset start | "
            f"validation success {percentage(clean.get('success_rate'))} | "
            f"avg successful steps {steps(clean.get('mean_steps_on_success'))} | "
            f"oracle-optimal actions {percentage(clean.get('oracle_action_agreement_rate'))}"
        )
    by_relation = evaluation.get("by_target_relation", {})
    for relation in ("same_room", "adjacent_room", "diagonal_room", "doorway_start"):
        if relation in by_relation:
            group = by_relation[relation]
            lines.append(
                f"    {relation:14s} success {percentage(group.get('success_rate')):>6s} "
                f"({group.get('successes', 0)}/{group.get('episodes', 0)}) | "
                f"avg successful steps {steps(group.get('mean_steps_on_success'))}"
            )
    diagnostics = evaluation.get("diagnostics", {})
    if diagnostics:
        lines.append(
            "    policy diagnostics | "
            f"oracle-optimal actions {percentage(diagnostics.get('oracle_action_agreement_rate'))} | "
            f"invalid actions {percentage(diagnostics.get('invalid_action_rate'))} | "
            f"repeated states {percentage(diagnostics.get('repeated_state_rate'))}"
        )
        action_counts = diagnostics.get("action_counts", {})
        if action_counts:
            action_total = sum(action_counts.values()) or 1
            lines.append(
                "    greedy action mix  | "
                + " | ".join(
                    f"{action}={count / action_total:.1%}"
                    for action, count in action_counts.items()
                )
            )
        lines.append(
            "    Q diagnostics      | "
            f"valid mean {number(diagnostics.get('valid_q_mean'))} | "
            f"abs max {number(diagnostics.get('valid_q_abs_max'))} | "
            f"chosen margin {number(diagnostics.get('chosen_q_margin_mean'))} | "
            f"forward-v-turn {number(diagnostics.get('forward_vs_turn_q_margin_mean'))} | "
            f"oracle margin {number(diagnostics.get('oracle_q_margin_mean'))} "
            f"({percentage(diagnostics.get('oracle_q_margin_positive_rate'))} positive)"
        )
    for heading, key in (
        ("start-room success ", "by_start_room"),
        ("target-room success", "by_target_room"),
    ):
        groups = evaluation.get(key, {})
        room_parts = [
            f"{room}={percentage(group.get('success_rate'))}({group.get('successes', 0)}/{group.get('episodes', 0)})"
            for room, group in groups.items()
            if group.get("episodes")
        ]
        if room_parts:
            lines.append(f"    {heading} | " + " | ".join(room_parts))
    return "\n".join(lines)


# ==============================================================================
# Multi-Candidate Concurrent Trainer
# ==============================================================================

def train_concurrent_candidates(
    candidates: List[CandidateConfig],
    device: str,
    output_dir: Path,
) -> List[Dict[str, Any]]:
    """Step K candidate agents in lockstep inside ONE process on device."""
    num_candidates = len(candidates)
    slots = [CandidateSlot(cfg, device, i) for i, cfg in enumerate(candidates)]
    results: List[Dict[str, Any]] = []

    print(f"\n[SWEEP RUNNER] Starting batch of {num_candidates} candidate agent(s) on {device}:")
    for s in slots:
        c = s.config
        print(f"  - {c.experiment_name}: gamma={c.gamma}, lr={c.learning_rate:g}, eps={c.min_epsilon}, dueling={c.dueling}")
    print("=" * 80, flush=True)

    start_time = time.time()
    active_slots = list(slots)

    while active_slots:
        for slot in list(active_slots):
            cfg = slot.config
            # 1. Epsilon schedule
            prog = slot.episodes_completed / max(1, cfg.episodes * cfg.decay_fraction)
            epsilon = max(cfg.min_epsilon, 1.0 - prog)
            slot.agent.auxiliary_active = (
                cfg.auxiliary_gate_epsilon is None or epsilon <= cfg.auxiliary_gate_epsilon
            )

            # 2. Select action
            action = slot.agent.act(slot.state, slot.target, epsilon=epsilon)

            # 3. Step environment
            _, reward, terminated, truncated, _ = slot.env.step(action)
            next_state = slot.env.get_grid_state()
            next_state["prev_action"] = action

            new_dist = (
                slot.oracle.distance(next_state)
                if slot.oracle is not None
                else compute_reward_shaping_distance(
                    next_state, slot.target, cfg.reward_shaping_strategy, cfg.grid_size
                )
            )

            success = next_state.get("carrying") == slot.target or (terminated and reward > 0)
            consecutive_turn = (
                cfg.consecutive_turn_penalty > 0.0
                and action in (0, 1)
                and slot.prev_action in (0, 1)
            )
            turn_penalty = -cfg.consecutive_turn_penalty if consecutive_turn else 0.0
            shaped_reward = (
                float(reward)
                + progress_reward(slot.distance, new_dist)
                - STEP_PENALTY
                + invalid_action_penalty(action, slot.state, next_state)
                + turn_penalty
            )
            terminal = success or truncated

            optimal_action_mask = None
            if cfg.auxiliary_oracle_loss_weight > 0.0 and slot.oracle is not None:
                optimal_acts = slot.oracle.optimal_actions(slot.state)
                if optimal_acts:
                    optimal_action_mask = np.zeros(len(NAVIGATION_ACTIONS), dtype=bool)
                    optimal_action_mask[list(optimal_acts)] = True

            encoded_state = slot.agent.encode(slot.state, slot.target)
            encoded_next = slot.agent.encode(next_state, slot.target)
            transition = Transition(
                state=encoded_state,
                action=action,
                reward=shaped_reward,
                next_state=encoded_next,
                done=success,
                optimal_action_mask=optimal_action_mask,
                next_valid_action_mask=valid_action_mask(next_state),
            )

            signature = (
                encoded_state.tobytes(),
                action,
                encoded_next.tobytes(),
                terminal,
                round(shaped_reward, 6),
            )
            if signature not in slot.episode_transition_signatures:
                slot.episode_transition_signatures.add(signature)
                slot.episode_replay_transitions.append(transition)
                slot.agent.add(transition)
                slot.accepted_transitions += 1
                slot.steps_collected += 1

                # Train every train_frequency steps
                if slot.accepted_transitions % cfg.train_frequency == 0:
                    loss = slot.agent.update(batch_size=cfg.batch_size)
                    if loss is not None:
                        slot.total_loss += loss
                        slot.loss_updates += 1
                        if cfg.target_update_tau > 0.0:
                            slot.agent.sync_target(cfg.target_update_tau)
                        elif slot.agent.updates % cfg.target_update_interval == 0:
                            slot.agent.sync_target()

            slot.episode_return += shaped_reward
            slot.episode_env_return += float(reward)
            slot.episode_steps += 1
            slot.state = next_state
            slot.prev_action = action
            slot.distance = new_dist

            # Episode completed
            if terminal:
                slot.episodes_completed += 1
                slot.total_successes += int(success)
                slot.recent_successes.append(float(success))

                if success:
                    slot.agent.retain_successful_episode_for_goal(
                        slot.target, slot.episode_replay_transitions
                    )

                # Periodic training progress every 100 episodes
                if slot.episodes_completed % 100 == 0:
                    recent_succ = sum(slot.recent_successes) / max(1, len(slot.recent_successes))
                    avg_loss = (slot.total_loss / slot.loss_updates) if slot.loss_updates > 0 else 0.0
                    print(
                        f"[{cfg.experiment_name}] episode {slot.episodes_completed:5d}/{cfg.episodes} "
                        f"({slot.episodes_completed / cfg.episodes:>5.1%}) | "
                        f"recent success {recent_succ:>6.1%} | "
                        f"epsilon {epsilon:.3f} | "
                        f"loss {avg_loss:.4f} (updates {slot.loss_updates:,})",
                        flush=True,
                    )

                # Periodic evaluation
                if slot.episodes_completed % cfg.evaluation_interval == 0:
                    eval_rec = evaluate_navigation_policy(
                        agent=slot.agent,
                        grid_size=cfg.grid_size,
                        num_keys=cfg.num_keys,
                        episodes=cfg.evaluation_episodes,
                        seed=cfg.evaluation_seed,
                        layout=cfg.layout,
                        key_placement=cfg.key_placement,
                        max_steps=cfg.max_steps,
                        present_keys_min=cfg.present_keys_min,
                        interrupted_start_fraction=cfg.interrupted_start_fraction,
                    )
                    eval_succ = float(eval_rec["success_rate"])
                    oracle_agree = float(eval_rec["diagnostics"]["oracle_action_agreement_rate"] or 0.0)
                    mean_steps = float(eval_rec["mean_steps_on_success"] or 0.0)

                    warmup_episodes = int(cfg.episodes * cfg.decay_fraction)
                    if slot.episodes_completed >= warmup_episodes:
                        slot.min_eval_success_after_warmup = min(
                            slot.min_eval_success_after_warmup, eval_succ
                        )

                    eval_entry = {
                        "episode": slot.episodes_completed,
                        "success_rate": eval_succ,
                        "oracle_agreement": oracle_agree,
                        "mean_steps_on_success": mean_steps,
                    }
                    slot.evaluation_history.append(eval_entry)

                    score, oracle_score = _evaluation_scores(eval_rec)
                    is_best = slot.best_score is None or score > slot.best_score
                    is_best_oracle = (
                        slot.best_oracle_score is None or oracle_score > slot.best_oracle_score
                    )

                    ckpt_p = Path(cfg.checkpoint_path)
                    if is_best:
                        slot.best_score = score
                        slot.agent.save(
                            ckpt_p,
                            metadata={"selected_at_episode": slot.episodes_completed, "evaluation": eval_rec},
                        )
                    if is_best_oracle:
                        slot.best_oracle_score = oracle_score
                        slot.agent.save(
                            _best_oracle_checkpoint_path(ckpt_p),
                            metadata={"selected_at_episode": slot.episodes_completed, "evaluation": eval_rec},
                        )

                    report_str = format_evaluation_report(
                        experiment_name=cfg.experiment_name,
                        episode=slot.episodes_completed,
                        evaluation=eval_rec,
                        is_best=is_best,
                        is_best_oracle=is_best_oracle,
                        training_updates=slot.agent.updates,
                    )
                    print(report_str, flush=True)

                # Reset for next episode or finish
                if slot.episodes_completed >= cfg.episodes:
                    active_slots.remove(slot)
                    slot.close()
                    slot.agent.save(_last_checkpoint_path(cfg.checkpoint_path))

                    final_eval = evaluate_navigation_policy(
                        agent=slot.agent,
                        grid_size=cfg.grid_size,
                        num_keys=cfg.num_keys,
                        episodes=cfg.evaluation_episodes,
                        seed=cfg.evaluation_seed,
                        layout=cfg.layout,
                        key_placement=cfg.key_placement,
                        max_steps=cfg.max_steps,
                        present_keys_min=cfg.present_keys_min,
                        interrupted_start_fraction=cfg.interrupted_start_fraction,
                    )
                    final_succ = float(final_eval["success_rate"])
                    best_succ = slot.best_score[0] if slot.best_score else final_succ
                    dip = max(0.0, best_succ - slot.min_eval_success_after_warmup)
                    elapsed = round(time.time() - start_time, 1)

                    res = {
                        "experiment_name": cfg.experiment_name,
                        "episodes": cfg.episodes,
                        "wall_seconds": elapsed,
                        "steps_per_second": int(slot.steps_collected / max(0.1, elapsed)),
                        "final_success_rate": final_succ,
                        "best_success_rate": best_succ,
                        "min_success_after_warmup": slot.min_eval_success_after_warmup,
                        "dip_magnitude": dip,
                        "oracle_agreement_rate": float(final_eval["diagnostics"]["oracle_action_agreement_rate"] or 0.0),
                        "mean_steps_on_success": float(final_eval["mean_steps_on_success"] or 0.0),
                        "checkpoint_path": cfg.checkpoint_path,
                        "evaluation_history": slot.evaluation_history,
                        "config": asdict(cfg),
                    }
                    results.append(res)
                    print(
                        f"[{cfg.experiment_name}] Finished! Final: {final_succ:.1%} | "
                        f"Best: {best_succ:.1%} | 4k-Dip: {dip:.1%}\n",
                        flush=True,
                    )
                else:
                    slot.reset_env()

    return results


def _run_batch_worker(args_tuple: Tuple[List[CandidateConfig], str, str]) -> List[Dict[str, Any]]:
    """Spawn-safe top-level worker for multi-GPU execution."""
    chunk, device_str, out_dir_str = args_tuple
    return train_concurrent_candidates(chunk, device_str, Path(out_dir_str))


# ==============================================================================
# Leaderboard Renderer & Presets
# ==============================================================================

CANONICAL_CONDITIONS: Dict[int, Dict[str, Any]] = {
    0: {"feature_strategy": "none", "reward_shaping_strategy": "manhattan", "auxiliary_oracle_loss_weight": 0.0},
    1: {"feature_strategy": "none", "reward_shaping_strategy": "bfs_action_oracle", "auxiliary_oracle_loss_weight": 0.0},
    2: {"feature_strategy": "doors_all4", "reward_shaping_strategy": "manhattan", "auxiliary_oracle_loss_weight": 0.0},
    3: {"feature_strategy": "doors_all4", "reward_shaping_strategy": "bfs_action_oracle", "auxiliary_oracle_loss_weight": 0.0},
    4: {"feature_strategy": "doors_correct", "reward_shaping_strategy": "manhattan", "auxiliary_oracle_loss_weight": 0.0},
    5: {"feature_strategy": "doors_correct", "reward_shaping_strategy": "bfs_action_oracle", "auxiliary_oracle_loss_weight": 0.0},
    6: {"feature_strategy": "doors_correct", "reward_shaping_strategy": "bfs_action_oracle", "auxiliary_oracle_loss_weight": 0.01},
}

SWEEP_PRESETS: Dict[str, List[Dict[str, Any]]] = {
    "stability": [
        {
            "experiment_name": "baseline_dqn_gamma0.95_rep250k",
            "gamma": 0.95,
            "dueling": False,
            "replay_capacity": 250_000,
            "stratified_replay": False,
            "target_update_tau": 0.005,
        },
        {
            "experiment_name": "anti_collapse_gamma0.95_rep500k_stratified",
            "gamma": 0.95,
            "dueling": True,
            "replay_capacity": 500_000,
            "stratified_replay": True,
            "target_update_tau": 0.0015,
        },
        {
            "experiment_name": "lower_gamma0.90_workaround",
            "gamma": 0.90,
            "dueling": False,
            "replay_capacity": 250_000,
            "stratified_replay": False,
            "target_update_tau": 0.005,
        },
        {
            "experiment_name": "full_suite_gamma0.95_tuned_lr",
            "gamma": 0.95,
            "learning_rate": 8e-5,
            "dueling": True,
            "replay_capacity": 500_000,
            "stratified_replay": True,
            "target_update_tau": 0.0015,
        },
    ],
    "learning_rate": [
        {"experiment_name": "lr_3e-5", "learning_rate": 3e-5},
        {"experiment_name": "lr_1e-4", "learning_rate": 1e-4},
        {"experiment_name": "lr_3e-4", "learning_rate": 3e-4},
    ],
    "quick_test": [
        {"experiment_name": "quick_g95", "gamma": 0.95, "episodes": 200, "evaluation_interval": 100},
        {"experiment_name": "quick_g90", "gamma": 0.90, "episodes": 200, "evaluation_interval": 100},
    ],
}


def render_leaderboard_table(results: List[Dict[str, Any]]) -> str:
    """Render a clean Markdown leaderboard ranking experiments by success rate and stability."""
    sorted_results = sorted(
        results,
        key=lambda r: (r["best_success_rate"], -r["dip_magnitude"], r["oracle_agreement_rate"]),
        reverse=True,
    )
    lines = [
        "# Primitive DQN Hyperparameter Sweep Leaderboard\n",
        "| Rank | Experiment | Gamma | LR | Eps Floor | Dueling | Replay | Best Succ % | Final Succ % | Mid-Training Dip | Oracle Agree % | Steps |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, r in enumerate(sorted_results, 1):
        cfg = r["config"]
        lr_str = f"{cfg['learning_rate']:.0e}".replace("-0", "-")
        lines.append(
            f"| **{rank}** | `{r['experiment_name']}` | "
            f"{cfg['gamma']} | {lr_str} | {cfg['min_epsilon']} | "
            f"{'Yes' if cfg['dueling'] else 'No'} | {cfg['replay_capacity']//1000}k | "
            f"**{r['best_success_rate']*100:.1f}%** | "
            f"{r['final_success_rate']*100:.1f}% | {r['dip_magnitude']*100:.1f}% | "
            f"{r['oracle_agreement_rate']*100:.1f}% | {r['mean_steps_on_success']:.1f} |"
        )
    return "\n".join(lines)


def build_sweep_candidates(
    args: argparse.Namespace,
    base_config: CandidateConfig,
    output_dir: Path,
) -> List[CandidateConfig]:
    indices_arg = getattr(args, "indices", None)
    sweep_cfg_arg = getattr(args, "sweep_config", None)
    if sweep_cfg_arg:
        with open(sweep_cfg_arg, "r") as fp:
            variations = json.load(fp)
    else:
        grid_keys = {}
        if getattr(args, "sweep_gammas", None) is not None:
            grid_keys["gamma"] = args.sweep_gammas
        if getattr(args, "sweep_lrs", None) is not None:
            grid_keys["learning_rate"] = args.sweep_lrs
        if getattr(args, "sweep_min_epsilons", None) is not None:
            grid_keys["min_epsilon"] = args.sweep_min_epsilons
        if getattr(args, "sweep_replay_capacities", None) is not None:
            grid_keys["replay_capacity"] = args.sweep_replay_capacities
        if getattr(args, "sweep_taus", None) is not None:
            grid_keys["target_update_tau"] = args.sweep_taus
        if getattr(args, "sweep_dueling", None) is not None:
            grid_keys["dueling"] = [d.lower() == "true" for d in args.sweep_dueling]

        grid_variations = []
        if grid_keys:
            names = list(grid_keys.keys())
            value_lists = [grid_keys[k] for k in names]
            for combo in itertools.product(*value_lists):
                var = dict(zip(names, combo))
                parts = []
                for k, v in var.items():
                    if isinstance(v, float):
                        parts.append(f"{k}_{v:g}")
                    elif isinstance(v, bool):
                        parts.append(f"{k}_{v}")
                    elif isinstance(v, int) and v >= 1000:
                        parts.append(f"{k}_{v//1000}k")
                    else:
                        parts.append(f"{k}_{v}")
                var["experiment_name"] = "_".join(parts)
                grid_variations.append(var)

        if indices_arg:
            idx_list = [int(x.strip()) for x in indices_arg.split(",") if x.strip()]
            index_variations = []
            for idx in idx_list:
                if idx not in CANONICAL_CONDITIONS:
                    raise ValueError(f"Unknown condition index {idx}. Available: {sorted(CANONICAL_CONDITIONS.keys())}")
                cond = dict(CANONICAL_CONDITIONS[idx])
                if getattr(args, "auxiliary_oracle_loss_weight", None) is not None:
                    if cond["auxiliary_oracle_loss_weight"] > 0.0:
                        cond["auxiliary_oracle_loss_weight"] = args.auxiliary_oracle_loss_weight
                if getattr(args, "auxiliary_margin", None) is not None:
                    cond["auxiliary_margin"] = args.auxiliary_margin
                index_variations.append({
                    "experiment_name": f"cond{idx}_{cond['feature_strategy']}_aux{cond['auxiliary_oracle_loss_weight']:g}",
                    **cond,
                })

            if grid_variations:
                variations = []
                for ivar in index_variations:
                    for gvar in grid_variations:
                        merged = dict(ivar)
                        merged.update({k: v for k, v in gvar.items() if k != "experiment_name"})
                        merged["experiment_name"] = f"{ivar['experiment_name']}_{gvar['experiment_name']}"
                        variations.append(merged)
            else:
                variations = index_variations
        elif grid_variations:
            variations = grid_variations
        else:
            variations = SWEEP_PRESETS.get(getattr(args, "sweep_preset", "stability"), SWEEP_PRESETS["stability"])

    candidates: List[CandidateConfig] = []
    for var in variations:
        cfg_dict = asdict(base_config)
        cfg_dict.update(var)
        cfg_dict["checkpoint_path"] = str(output_dir / f"{var['experiment_name']}.pt")
        candidates.append(CandidateConfig(**cfg_dict))
    return candidates


# ==============================================================================
# CLI Launcher
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-candidate concurrent sweep for primitive DQNs.")
    parser.add_argument("--episodes", type=int, default=5_000, help="Episodes per agent.")
    parser.add_argument("--decay_fraction", type=float, default=0.60, help="Fraction of episodes over which epsilon decays to min_epsilon.")
    parser.add_argument("--min_epsilon", type=float, default=0.25, help="Minimum exploration epsilon floor.")
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--num_keys", type=int, default=6)
    parser.add_argument("--layout", choices=("open", "four_rooms"), default="four_rooms")
    parser.add_argument("--key_placement", choices=KEY_PLACEMENTS, default="uniform")
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dueling", action="store_true", default=False, help="Use Dueling Q-Network (default: False).")
    parser.add_argument("--no_dueling", dest="dueling", action="store_false")
    parser.add_argument("--replay_capacity", type=int, default=500_000)
    parser.add_argument("--successful_replay_fraction", type=float, default=0.20, help="Fraction of sampled replay transitions from successful episodes.")
    parser.add_argument("--target_update_tau", type=float, default=0.0015)
    parser.add_argument("--auxiliary_margin", type=float, default=0.10, help="Margin for auxiliary oracle ranking loss.")
    parser.add_argument("--auxiliary_oracle_loss_weight", type=float, default=None, help="Loss weight for BFS auxiliary oracle ranking loss.")
    parser.add_argument("--evaluation_interval", type=int, default=500, help="Interval of episodes between evaluation runs.")
    parser.add_argument("--evaluation_episodes", type=int, default=100, help="Number of evaluation episodes per run.")
    parser.add_argument("--max_concurrent", type=int, default=8, help="Max candidate agents running concurrently in 1 process.")
    parser.add_argument("--gpus", default=None, help="Comma-separated GPU IDs, e.g. 0,1. Distributes conditions across GPUs concurrently with 1 process per GPU.")
    parser.add_argument("--indices", default=None, help="Comma-separated canonical condition indices, e.g. 5,6 to run the controlled BFS auxiliary loss comparison.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_dir", default="results/sweep_primitive_dqn")
    parser.add_argument("--sweep_preset", choices=list(SWEEP_PRESETS.keys()), default="stability", help="Preset sweep configuration to run.")
    parser.add_argument("--sweep_gammas", type=float, nargs="+", default=None, help="Sweep list of gamma values (e.g. 0.90 0.93 0.95 0.97).")
    parser.add_argument("--sweep_lrs", type=float, nargs="+", default=None, help="Sweep list of learning rates (e.g. 3e-5 1e-4 3e-4).")
    parser.add_argument("--sweep_min_epsilons", type=float, nargs="+", default=None, help="Sweep list of min_epsilon floors (e.g. 0.15 0.25 0.35).")
    parser.add_argument("--sweep_replay_capacities", type=int, nargs="+", default=None, help="Sweep list of replay capacities (e.g. 250000 500000).")
    parser.add_argument("--sweep_taus", type=float, nargs="+", default=None, help="Sweep list of Polyak target taus (e.g. 0.001 0.002 0.005).")
    parser.add_argument("--sweep_dueling", type=str, nargs="+", choices=("true", "false"), default=None, help="Sweep dueling architecture (true false).")
    parser.add_argument("--sweep_config", type=str, default=None, help="JSON file with custom list of configuration dicts to sweep.")
    parser.add_argument("--dry_run", action="store_true", default=False, help="Run quick 20-episode test.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    devices: List[str]
    if args.gpus:
        gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
        devices = [f"cuda:{g}" for g in gpu_ids]
    elif args.device:
        devices = [args.device]
    else:
        if torch.cuda.is_available():
            devices = ["cuda:0"]
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            devices = ["mps"]
        else:
            devices = ["cpu"]

    episodes = 20 if args.dry_run else args.episodes
    eval_interval = 10 if args.dry_run else args.evaluation_interval
    eval_episodes = 10 if args.dry_run else args.evaluation_episodes

    base_config = CandidateConfig(
        experiment_name="base",
        episodes=episodes,
        min_epsilon=args.min_epsilon,
        decay_fraction=args.decay_fraction,
        grid_size=args.grid_size,
        num_keys=args.num_keys,
        layout=args.layout,
        key_placement=args.key_placement,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        hidden_dim=args.hidden_dim,
        dueling=args.dueling,
        replay_capacity=args.replay_capacity,
        successful_replay_fraction=args.successful_replay_fraction,
        target_update_tau=args.target_update_tau,
        auxiliary_margin=args.auxiliary_margin,
        auxiliary_oracle_loss_weight=args.auxiliary_oracle_loss_weight if args.auxiliary_oracle_loss_weight is not None else 0.01,
        evaluation_interval=eval_interval,
        evaluation_episodes=eval_episodes,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = build_sweep_candidates(args, base_config, out_dir)
    print(f"\n[SWEEP LAUNCHER] Total Candidate Agents to Train: {len(candidates)}")
    print(f"Target Device(s): {', '.join(devices)} | Max Concurrent per Process: {args.max_concurrent}\n")

    all_results: List[Dict[str, Any]] = []

    if len(devices) > 1 and len(candidates) > 1:
        # Multi-GPU execution: partition candidates across devices with 1 worker process per GPU
        chunks_per_device: List[List[CandidateConfig]] = [[] for _ in range(len(devices))]
        indices_arg = getattr(args, "indices", None)
        if indices_arg:
            idx_list = [int(x.strip()) for x in indices_arg.split(",") if x.strip()]
            idx_to_slot = {idx: d_idx % len(devices) for d_idx, idx in enumerate(idx_list)}
            for cand in candidates:
                assigned = False
                for idx in idx_list:
                    if cand.experiment_name.startswith(f"cond{idx}_"):
                        chunks_per_device[idx_to_slot[idx]].append(cand)
                        assigned = True
                        break
                if not assigned:
                    chunks_per_device[0].append(cand)
        else:
            chunk_size = (len(candidates) + len(devices) - 1) // len(devices)
            for i, cand in enumerate(candidates):
                slot_idx = min(i // chunk_size, len(devices) - 1)
                chunks_per_device[slot_idx].append(cand)

        worker_tasks = [
            (chunks_per_device[d_idx], devices[d_idx], str(out_dir))
            for d_idx in range(len(devices))
            if chunks_per_device[d_idx]
        ]
        print(f">>> Launching parallel execution across {len(worker_tasks)} GPU worker(s)...")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=len(worker_tasks), mp_context=mp.get_context("spawn")
        ) as executor:
            future_to_dev = {
                executor.submit(_run_batch_worker, task): task[1]
                for task in worker_tasks
            }
            for future in concurrent.futures.as_completed(future_to_dev):
                dev_name = future_to_dev[future]
                res_list = future.result()
                all_results.extend(res_list)
                print(f"[WORKER DONE] Completed batch on {dev_name} ({len(res_list)} candidates).")
    else:
        # Single device: chunk batches of size <= max_concurrent to protect host RAM
        active_device = devices[0]
        chunk_size = max(1, args.max_concurrent)
        for chunk_idx in range(0, len(candidates), chunk_size):
            chunk = candidates[chunk_idx : chunk_idx + chunk_size]
            print(f">>> Running Batch {chunk_idx // chunk_size + 1}/{(len(candidates) + chunk_size - 1) // chunk_size} ({len(chunk)} candidates) on {active_device}...")
            chunk_res = train_concurrent_candidates(chunk, active_device, out_dir)
            all_results.extend(chunk_res)

    # Save outputs
    json_path = out_dir / "sweep_results.json"
    with open(json_path, "w") as fp:
        json.dump(all_results, fp, indent=2)

    md_table = render_leaderboard_table(all_results)
    md_path = out_dir / "sweep_leaderboard.md"
    with open(md_path, "w") as fp:
        fp.write(md_table)

    print("\n" + "=" * 80)
    print(md_table)
    print("=" * 80)
    print(f"\nSaved sweep results to {json_path}")
    print(f"Saved sweep leaderboard to {md_path}\n")


if __name__ == "__main__":
    main()
