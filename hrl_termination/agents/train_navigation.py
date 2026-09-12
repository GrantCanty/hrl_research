"""Training loop for the goal-conditioned navigation skill."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import random
from typing import Any, Callable, Deque

import numpy as np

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
    reward_shaping_description,
)
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv


def _last_checkpoint_path(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    return path.with_name(f"{path.stem}.last{path.suffix}")


def _best_oracle_checkpoint_path(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    return path.with_name(f"{path.stem}.best_oracle{path.suffix}")


def _evaluation_scores(
    evaluation: dict[str, object],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return primary and diagnostic checkpoint-selection scores.

    The deployable checkpoint prioritises task success, then uses oracle
    agreement and path length only to resolve ties.  A separate diagnostic
    checkpoint prioritises oracle agreement.
    """
    success = float(evaluation["success_rate"])
    diagnostics = evaluation["diagnostics"]
    oracle_value = diagnostics["oracle_action_agreement_rate"]
    oracle_agreement = (
        float(oracle_value) if oracle_value is not None else float("-inf")
    )
    steps_value = evaluation["mean_steps_on_success"]
    negative_success_steps = (
        -float(steps_value) if steps_value is not None else float("-inf")
    )
    return (
        (success, oracle_agreement, negative_success_steps),
        (oracle_agreement, success, negative_success_steps),
    )


def train_navigation_dqn(
    *, grid_size: int = 8, num_keys: int = 6, episodes: int = 2_000,
    layout: str = "open", key_placement: str = "uniform",
    max_steps: int = 100, seed: int = 42,
    feature_strategy: str = "none", reward_shaping_strategy: str = "manhattan",
    decay_fraction: float = 0.7,
    hidden_dim: int = 128, learning_rate: float = 1e-4, gamma: float = 0.95,
    auxiliary_oracle_loss_weight: float = 0.0,
    auxiliary_gate_epsilon: float | None = 0.3,
    auxiliary_margin: float = 0.1,
    present_keys_min: int = 1,
    interrupted_start_fraction: float = 0.3,
    min_epsilon: float = 0.30,
    replay_capacity: int = 250_000, replay_warmup: int = 5_000,
    successful_replay_fraction: float = 0.0,
    train_frequency: int = 4, target_update_interval: int = 2_000,
    target_update_tau: float = 0.005,
    evaluation_interval: int = 500, evaluation_episodes: int = 100,
    evaluation_seed: int = 100_000,
    checkpoint_path: str | Path = "checkpoints/primitive_navigation_dqn.pt",
    device: str | None = None,
    progress: Callable[[int, float, dict[str, float | int | None]], None] | None = None,
    evaluation_progress: Callable[[int, dict[str, object], bool], None] | None = None,
    checkpoint_metadata: dict[str, Any] | None = None,
    consecutive_turn_penalty: float = 0.03,
    include_previous_action: bool = True,
    report_clean_evaluation: bool = True,
    dueling: bool = False,
) -> GoalConditionedDQN:
    """Train a goal-conditioned Double DQN on one fixed navigation condition."""
    if evaluation_interval <= 0:
        raise ValueError("evaluation_interval must be positive")
    if not 0.0 <= min_epsilon <= 1.0:
        raise ValueError("min_epsilon must be in [0, 1]")
    if not 1 <= present_keys_min <= num_keys:
        raise ValueError("present_keys_min must be between 1 and num_keys")
    if not 0.0 <= interrupted_start_fraction <= 1.0:
        raise ValueError("interrupted_start_fraction must be in [0, 1]")
    if train_frequency <= 0 or target_update_interval <= 0:
        raise ValueError("training and target-update intervals must be positive")
    if not 0.0 <= target_update_tau <= 1.0:
        raise ValueError("target_update_tau must be in [0, 1]")
    if (
        auxiliary_oracle_loss_weight > 0.0
        and reward_shaping_strategy != "bfs_action_oracle"
    ):
        raise ValueError(
            "The auxiliary oracle-action loss requires bfs_action_oracle shaping."
        )
    checkpoint_path = Path(checkpoint_path)
    env = DynamicGoalEnv(
        grid_size=grid_size,
        num_keys=num_keys,
        layout=layout,
        key_placement=key_placement,
        max_steps=max_steps,
        goal_change_config={"fixed_change_step": max_steps + 1},
        seed=seed,
    )
    goal_names = list(env.goal_colors)
    # Independent of the agent's exploration RNG, so changing the episode-start
    # distribution never shifts exploration or replay sampling.
    distribution_rng = random.Random(seed + 2)
    agent = GoalConditionedDQN(
        goal_names,
        grid_size,
        hidden_dim=hidden_dim,
        learning_rate=learning_rate,
        gamma=gamma,
        seed=seed,
        device=device,
        feature_strategy=feature_strategy,
        auxiliary_oracle_loss_weight=auxiliary_oracle_loss_weight,
        auxiliary_margin=auxiliary_margin,
        replay_capacity=replay_capacity,
        replay_warmup=replay_warmup,
        successful_replay_fraction=successful_replay_fraction,
        include_previous_action=include_previous_action,
        dueling=dueling,
    )
    agent.auxiliary_gate_epsilon = auxiliary_gate_epsilon
    metrics_history: list[dict[str, object]] = []
    evaluation_history: list[dict[str, object]] = []
    recent_success: Deque[int] = deque(maxlen=100)
    best_selection_score: tuple[float, float, float] = (
        float("-inf"), float("-inf"), float("-inf")
    )
    best_oracle_selection_score: tuple[float, float, float] = (
        float("-inf"), float("-inf"), float("-inf")
    )
    best_evaluation_success = 0.0
    best_evaluation_episode = 0
    best_evaluation_oracle_agreement: float | None = None
    best_evaluation_mean_steps_on_success: float | None = None
    best_oracle_agreement = float("-inf")
    best_oracle_evaluation_success = 0.0
    best_oracle_evaluation_episode = 0
    accepted_transitions = 0
    duplicate_transitions_skipped = 0
    total_loss = 0.0
    total_loss_updates = 0
    reporting_loss = 0.0
    reporting_loss_updates = 0
    total_td_loss = 0.0
    reporting_td_loss = 0.0
    total_auxiliary_loss = 0.0
    total_auxiliary_updates = 0
    reporting_auxiliary_loss = 0.0
    reporting_auxiliary_updates = 0
    last_update_loss: float | None = None
    total_successes = 0
    total_steps = 0
    total_environment_return = 0.0
    total_shaped_return = 0.0
    base_metadata = dict(checkpoint_metadata or {})
    base_metadata.update({
        "num_keys": num_keys,
        "goal_colors": list(goal_names),
        "key_placement": key_placement,
        "layout": layout,
        "grid_size": grid_size,
        "present_keys_min": present_keys_min,
        "interrupted_start_fraction": interrupted_start_fraction,
        "auxiliary_oracle_loss_weight": auxiliary_oracle_loss_weight,
        "auxiliary_margin": auxiliary_margin,
        "reward_shaping_strategy": reward_shaping_strategy,
        "reward_shaping_description": reward_shaping_description(
            reward_shaping_strategy
        ),
        "training_distribution": (
            "each episode keeps a uniformly drawn number of keys on the floor "
            f"in [{present_keys_min}, {num_keys}] (the target is always kept) "
            f"and starts from an interrupted rollout toward another key with "
            f"probability {interrupted_start_fraction:g}"
        ),
    })
    for episode in range(episodes):
        env.reset(seed=seed + episode)
        target = env.goal_colors[episode % len(env.goal_colors)]
        env.current_goal = target
        env.mission = f"pick up the {target} key"
        sample_present_keys(env, target, present_keys_min, distribution_rng)
        prev_action: int | None = None
        if (
            interrupted_start_fraction > 0.0
            and distribution_rng.random() < interrupted_start_fraction
        ):
            prev_action = interrupted_start(env, agent, target, distribution_rng)
        state = env.get_grid_state()
        action_oracle = (
            ActionDistanceOracle(target)
            if reward_shaping_strategy == "bfs_action_oracle" else None
        )
        done = False
        success = False
        loss = None
        episode_return = 0.0
        episode_environment_return = 0.0
        episode_steps = 0
        episode_replay_transitions: list[Transition] = []
        episode_transition_signatures: set[tuple] = set()
        for _ in range(max_steps):
            state["prev_action"] = prev_action
            old_distance = (
                action_oracle.distance(state)
                if action_oracle is not None
                else compute_reward_shaping_distance(
                    state, target, reward_shaping_strategy, grid_size
                )
            )
            epsilon = max(
                min_epsilon,
                1.0 - episode / (episodes * decay_fraction),
            )
            # Ranking supervision only once greedy actions dominate the replay.
            # Above the gate the replay is random walks, where the oracle labels
            # a turn as optimal in ~3 headings out of 4; the loss then teaches
            # turning and holds the greedy policy in a spin until epsilon falls.
            agent.auxiliary_active = (
                auxiliary_gate_epsilon is None or epsilon <= auxiliary_gate_epsilon
            )
            optimal_action_mask = None
            if auxiliary_oracle_loss_weight > 0.0 and action_oracle is not None:
                optimal_actions = action_oracle.optimal_actions(state)
                if optimal_actions:
                    optimal_action_mask = np.zeros(len(NAVIGATION_ACTIONS), dtype=bool)
                    optimal_action_mask[list(optimal_actions)] = True
            action = agent.act(state, target, epsilon=epsilon)
            _, reward, terminated, truncated, _ = env.step(action)
            next_state = env.get_grid_state()
            next_state["prev_action"] = action
            new_distance = (
                action_oracle.distance(next_state)
                if action_oracle is not None
                else compute_reward_shaping_distance(
                    next_state, target, reward_shaping_strategy, grid_size
                )
            )
            success = next_state.get("carrying") == target or (terminated and reward > 0)
            consecutive_turn = (
                consecutive_turn_penalty > 0.0
                and action in (0, 1)
                and prev_action in (0, 1)
            )
            turn_penalty = -consecutive_turn_penalty if consecutive_turn else 0.0
            shaped_reward = (
                float(reward)
                + progress_reward(old_distance, new_distance)
                - STEP_PENALTY
                + invalid_action_penalty(action, state, next_state)
                + turn_penalty
            )
            terminal = success or truncated
            encoded_state = agent.encode(state, target)
            encoded_next_state = agent.encode(next_state, target)
            transition = Transition(
                state=encoded_state,
                action=action,
                reward=shaped_reward,
                next_state=encoded_next_state,
                done=success,
                optimal_action_mask=optimal_action_mask,
                next_valid_action_mask=valid_action_mask(next_state),
            )
            transition_signature = (
                encoded_state.tobytes(),
                action,
                encoded_next_state.tobytes(),
                terminal,
                round(shaped_reward, 6),
            )
            is_new_episode_transition = (
                transition_signature not in episode_transition_signatures
            )
            loss = None
            if is_new_episode_transition:
                episode_transition_signatures.add(transition_signature)
                episode_replay_transitions.append(transition)
                agent.add(transition)
                accepted_transitions += 1
                if accepted_transitions % train_frequency == 0:
                    loss = agent.update()
            else:
                duplicate_transitions_skipped += 1
            if loss is not None:
                last_update_loss = loss
                total_loss += loss
                total_loss_updates += 1
                reporting_loss += loss
                reporting_loss_updates += 1
                td_loss = float(agent.last_update_metrics["td_loss"])
                total_td_loss += td_loss
                reporting_td_loss += td_loss
                auxiliary_loss = agent.last_update_metrics["auxiliary_loss"]
                if auxiliary_loss is not None:
                    total_auxiliary_loss += float(auxiliary_loss)
                    total_auxiliary_updates += 1
                    reporting_auxiliary_loss += float(auxiliary_loss)
                    reporting_auxiliary_updates += 1
            if loss is not None:
                if target_update_tau > 0.0:
                    agent.sync_target(target_update_tau)
                elif agent.updates % target_update_interval == 0:
                    agent.sync_target()
            episode_return += shaped_reward
            episode_environment_return += float(reward)
            episode_steps += 1
            state = next_state
            prev_action = action
            done = terminal
            if done:
                break
        recent_success.append(float(success if done else False))
        if len(recent_success) > 100:
            recent_success.pop(0)
        total_successes += int(success if done else False)
        total_environment_return += episode_environment_return
        total_shaped_return += episode_return
        total_steps += episode_steps
        if success:
            agent.retain_successful_episode(episode_replay_transitions)
        if (episode + 1) % 100 == 0 or episode == 0:
            recent_success_rate = sum(recent_success) / len(recent_success)
            mean_reporting_loss = (
                reporting_loss / reporting_loss_updates
                if reporting_loss_updates else None
            )
            loss_report: dict[str, float | int | None] = {
                "mean_total_loss": mean_reporting_loss,
                "mean_td_loss": (
                    reporting_td_loss / reporting_loss_updates
                    if reporting_loss_updates else None
                ),
                "mean_auxiliary_loss": (
                    reporting_auxiliary_loss / reporting_auxiliary_updates
                    if reporting_auxiliary_updates else None
                ),
                "mean_weighted_auxiliary_loss": (
                    auxiliary_oracle_loss_weight
                    * reporting_auxiliary_loss / reporting_auxiliary_updates
                    if reporting_auxiliary_updates else None
                ),
                "loss_updates": reporting_loss_updates,
                "auxiliary_updates": reporting_auxiliary_updates,
                "auxiliary_active": agent.auxiliary_active,
            }
            metrics_history.append({
                "episode": episode + 1,
                "recent_success_rate": recent_success_rate,
                "last_loss": last_update_loss,
                **loss_report,
            })
            if progress:
                progress(episode + 1, recent_success_rate, loss_report)
            reporting_loss = 0.0
            reporting_td_loss = 0.0
            reporting_auxiliary_loss = 0.0
            reporting_loss_updates = 0
            reporting_auxiliary_updates = 0

        should_evaluate = (
            (episode + 1) % evaluation_interval == 0
            or episode + 1 == episodes
        )
        if should_evaluate:
            # Selection is made under the deployment distribution: the option
            # is launched mid-trajectory with keys already collected, so a
            # checkpoint chosen on clean reset-start episodes would be chosen
            # on a task it is never asked to do.
            evaluation = evaluate_navigation_policy(
                agent,
                grid_size=grid_size,
                num_keys=num_keys,
                layout=layout,
                key_placement=key_placement,
                max_steps=max_steps,
                episodes=evaluation_episodes,
                seed=evaluation_seed,
                present_keys_min=present_keys_min,
                interrupted_start_fraction=interrupted_start_fraction,
            )
            evaluation["training_updates"] = agent.updates
            if report_clean_evaluation:
                clean = evaluate_navigation_policy(
                    agent,
                    grid_size=grid_size,
                    num_keys=num_keys,
                    layout=layout,
                    key_placement=key_placement,
                    max_steps=max_steps,
                    episodes=evaluation_episodes,
                    seed=evaluation_seed,
                )
                evaluation["clean_evaluation"] = {
                    "success_rate": clean["success_rate"],
                    "mean_steps_on_success": clean["mean_steps_on_success"],
                    "oracle_action_agreement_rate": (
                        clean["diagnostics"]["oracle_action_agreement_rate"]
                    ),
                }
            evaluation_success = float(evaluation["success_rate"])
            primary_score, oracle_score = _evaluation_scores(evaluation)
            is_best = primary_score > best_selection_score
            is_best_oracle = oracle_score > best_oracle_selection_score
            if is_best:
                best_selection_score = primary_score
                best_evaluation_success = evaluation_success
                oracle_value = evaluation["diagnostics"][
                    "oracle_action_agreement_rate"
                ]
                best_evaluation_oracle_agreement = (
                    float(oracle_value) if oracle_value is not None else None
                )
                steps_value = evaluation["mean_steps_on_success"]
                best_evaluation_mean_steps_on_success = (
                    float(steps_value) if steps_value is not None else None
                )
                best_evaluation_episode = episode + 1
            if is_best_oracle:
                best_oracle_selection_score = oracle_score
                best_oracle_agreement = oracle_score[0]
                best_oracle_evaluation_success = evaluation_success
                best_oracle_evaluation_episode = episode + 1
            evaluation_record: dict[str, object] = {
                "training_episode": episode + 1,
                **evaluation,
                "is_best": is_best,
                "is_best_oracle": is_best_oracle,
            }
            evaluation_history.append(evaluation_record)
            if is_best:
                agent.save(
                    checkpoint_path,
                    metadata={
                        **base_metadata,
                        "checkpoint_role": "best_greedy_evaluation",
                        "checkpoint_selection": (
                            "validation success, then oracle-action agreement, "
                            "then lower mean successful steps"
                        ),
                        "selected_at_training_episode": episode + 1,
                        "greedy_evaluation": evaluation_record,
                    },
                )
            if is_best_oracle:
                agent.save(
                    _best_oracle_checkpoint_path(checkpoint_path),
                    metadata={
                        **base_metadata,
                        "checkpoint_role": "best_oracle_action_agreement",
                        "checkpoint_selection": (
                            "oracle-action agreement, then validation success, "
                            "then lower mean successful steps"
                        ),
                        "selected_at_training_episode": episode + 1,
                        "greedy_evaluation": evaluation_record,
                    },
                )
            if evaluation_progress:
                evaluation_progress(episode + 1, evaluation_record, is_best)
    env.close()
    agent.training_metrics = {
        "episodes": episodes,
        "successes": total_successes,
        "success_rate": total_successes / episodes if episodes else 0.0,
        "mean_environment_return": total_environment_return / episodes if episodes else 0.0,
        "mean_shaped_return": total_shaped_return / episodes if episodes else 0.0,
        "mean_episode_steps": total_steps / episodes if episodes else 0.0,
        "final_recent_success_rate": sum(recent_success) / len(recent_success) if recent_success else 0.0,
        "last_loss": last_update_loss,
        "mean_loss": total_loss / total_loss_updates if total_loss_updates else None,
        "mean_td_loss": (
            total_td_loss / total_loss_updates if total_loss_updates else None
        ),
        "mean_auxiliary_loss": (
            total_auxiliary_loss / total_auxiliary_updates
            if total_auxiliary_updates else None
        ),
        "mean_weighted_auxiliary_loss": (
            auxiliary_oracle_loss_weight
            * total_auxiliary_loss / total_auxiliary_updates
            if total_auxiliary_updates else None
        ),
        "loss_updates": total_loss_updates,
        "auxiliary_updates": total_auxiliary_updates,
        "auxiliary_oracle_loss_weight": auxiliary_oracle_loss_weight,
        "auxiliary_margin": auxiliary_margin,
        "auxiliary_gate_epsilon": auxiliary_gate_epsilon,
        "num_keys": num_keys,
        "key_placement": key_placement,
        "present_keys_min": present_keys_min,
        "interrupted_start_fraction": interrupted_start_fraction,
        "reward_shaping_strategy": reward_shaping_strategy,
        "gamma": gamma,
        "min_epsilon": min_epsilon,
        "replay_capacity": replay_capacity,
        "replay_warmup": replay_warmup,
        "successful_replay_fraction": successful_replay_fraction,
        "train_frequency": train_frequency,
        "target_update_interval": target_update_interval,
        "target_update_tau": target_update_tau,
        "accepted_transitions": accepted_transitions,
        "duplicate_transitions_skipped": duplicate_transitions_skipped,
        "final_replay_size": len(agent.replay),
        "final_successful_replay_size": len(agent.successful_replay),
        "updates": agent.updates,
        "history": metrics_history,
        "evaluation_history": evaluation_history,
        "best_evaluation_success_rate": best_evaluation_success,
        "best_evaluation_oracle_action_agreement_rate": (
            best_evaluation_oracle_agreement
        ),
        "best_evaluation_mean_steps_on_success": (
            best_evaluation_mean_steps_on_success
        ),
        "best_evaluation_episode": best_evaluation_episode,
        "best_oracle_action_agreement_rate": best_oracle_agreement,
        "best_oracle_evaluation_success_rate": best_oracle_evaluation_success,
        "best_oracle_evaluation_episode": best_oracle_evaluation_episode,
        "best_checkpoint_path": str(checkpoint_path),
        "best_oracle_checkpoint_path": str(
            _best_oracle_checkpoint_path(checkpoint_path)
        ),
        "last_checkpoint_path": str(_last_checkpoint_path(checkpoint_path)),
    }
    last_metadata = {
        **base_metadata,
        "checkpoint_role": "final_training_state",
        "metrics": agent.training_metrics,
    }
    agent.save(_last_checkpoint_path(checkpoint_path), metadata=last_metadata)
    return agent
