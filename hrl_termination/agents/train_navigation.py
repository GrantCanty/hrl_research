"""Training loop for the goal-conditioned navigation skill."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN, Transition
from hrl_termination.agents.shaping import (
    ActionDistanceOracle,
    STEP_PENALTY,
    compute_reward_shaping_distance,
    invalid_action_penalty,
    progress_reward,
    reward_shaping_description,
)
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv


def evaluate_navigation_policy(
    agent: GoalConditionedDQN,
    *,
    grid_size: int,
    num_keys: int,
    layout: str,
    max_steps: int,
    episodes: int = 100,
    seed: int = 100_000,
) -> dict[str, float | int]:
    """Evaluate the current policy greedily on a fixed validation seed set."""
    if episodes <= 0:
        raise ValueError("evaluation episodes must be positive")

    env = DynamicGoalEnv(
        grid_size=grid_size,
        num_keys=num_keys,
        layout=layout,
        max_steps=max_steps,
        goal_change_config={"fixed_change_step": max_steps + 1},
        seed=seed,
    )
    successes = 0
    total_steps = 0
    try:
        for episode in range(episodes):
            env.reset(seed=seed + episode)
            target = env.goal_colors[episode % len(env.goal_colors)]
            env.current_goal = target
            env.mission = f"pick up the {target} key"
            state = env.get_grid_state()

            for steps in range(1, max_steps + 1):
                action = agent.act(state, target, epsilon=0.0)
                _, reward, terminated, truncated, _ = env.step(action)
                state = env.get_grid_state()
                if terminated or truncated:
                    successes += int(terminated and reward > 0)
                    total_steps += steps
                    break
    finally:
        env.close()

    return {
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes,
        "mean_steps": total_steps / episodes,
        "seed": seed,
    }


def _last_checkpoint_path(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    return path.with_name(f"{path.stem}.last{path.suffix}")


def train_navigation_dqn(
    *, grid_size: int = 8, num_keys: int = 4, episodes: int = 2_000,
    layout: str = "open", max_steps: int = 100, seed: int = 42,
    feature_strategy: str = "none", reward_shaping_strategy: str = "manhattan",
    decay_fraction: float = 0.7,
    hidden_dim: int = 128, learning_rate: float = 1e-3,
    checkpoint_path: str | Path, device: str | None = None,
    progress: Callable[[int, float, float | None], None] | None = None,
    evaluation_interval: int = 500, evaluation_episodes: int = 100,
    evaluation_seed: int = 100_000,
    evaluation_progress: Callable[[int, float, bool], None] | None = None,
    checkpoint_metadata: dict[str, object] | None = None,
) -> GoalConditionedDQN:
    """Train on stationary, randomly sampled subgoals with progress shaping."""
    if evaluation_interval <= 0:
        raise ValueError("evaluation_interval must be positive")
    env = DynamicGoalEnv(
        grid_size=grid_size, num_keys=num_keys, layout=layout,
        max_steps=max_steps,
        goal_change_config={"fixed_change_step": max_steps + 1}, seed=seed,
    )
    agent = GoalConditionedDQN(
        env.goal_colors, grid_size, hidden_dim=hidden_dim,
        learning_rate=learning_rate, seed=seed, device=device,
        feature_strategy=feature_strategy,
    )
    recent_success: list[float] = []
    metrics_history: list[dict[str, float | int | None]] = []
    total_successes = 0
    total_environment_return = 0.0
    total_shaped_return = 0.0
    total_steps = 0
    last_update_loss: float | None = None
    total_loss = 0.0
    total_loss_updates = 0
    reporting_loss = 0.0
    reporting_loss_updates = 0
    evaluation_history: list[dict[str, float | int | bool]] = []
    best_evaluation_success = -1.0
    best_evaluation_episode = 0
    base_metadata = dict(checkpoint_metadata or {})
    base_metadata["reward_shaping_description"] = reward_shaping_description(
        reward_shaping_strategy
    )
    for episode in range(episodes):
        _, _ = env.reset(seed=seed + episode)
        target = env.goal_colors[episode % len(env.goal_colors)]
        env.current_goal = target
        env.mission = f"pick up the {target} key"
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
        for _ in range(max_steps):
            old_distance = (
                action_oracle.distance(state)
                if action_oracle is not None
                else compute_reward_shaping_distance(
                    state, target, reward_shaping_strategy, grid_size
                )
            )
            epsilon = max(0.05, 1.0 - episode / (episodes * decay_fraction))
            action = agent.act(state, target, epsilon=epsilon)
            _, reward, terminated, truncated, _ = env.step(action)
            next_state = env.get_grid_state()
            new_distance = (
                action_oracle.distance(next_state)
                if action_oracle is not None
                else compute_reward_shaping_distance(
                    next_state, target, reward_shaping_strategy, grid_size
                )
            )
            success = next_state.get("carrying") == target or (terminated and reward > 0)
            shaped_reward = (
                float(reward)
                + progress_reward(old_distance, new_distance)
                - STEP_PENALTY
                + invalid_action_penalty(action, state, next_state)
            )
            terminal = success or truncated
            agent.add(Transition(agent.encode(state, target), action, shaped_reward, agent.encode(next_state, target), terminal))
            loss = agent.update()
            if loss is not None:
                last_update_loss = loss
                total_loss += loss
                total_loss_updates += 1
                reporting_loss += loss
                reporting_loss_updates += 1
            if agent.updates and agent.updates % 250 == 0:
                agent.sync_target()
            episode_return += shaped_reward
            episode_environment_return += float(reward)
            episode_steps += 1
            state = next_state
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
        if (episode + 1) % 100 == 0 or episode == 0:
            recent_success_rate = sum(recent_success) / len(recent_success)
            mean_reporting_loss = (
                reporting_loss / reporting_loss_updates
                if reporting_loss_updates else None
            )
            metrics_history.append({
                "episode": episode + 1,
                "recent_success_rate": recent_success_rate,
                "last_loss": last_update_loss,
                "mean_loss": mean_reporting_loss,
                "loss_updates": reporting_loss_updates,
            })
            if progress:
                progress(episode + 1, recent_success_rate, mean_reporting_loss)
            reporting_loss = 0.0
            reporting_loss_updates = 0

        should_evaluate = (
            (episode + 1) % evaluation_interval == 0
            or episode + 1 == episodes
        )
        if should_evaluate:
            evaluation = evaluate_navigation_policy(
                agent,
                grid_size=grid_size,
                num_keys=num_keys,
                layout=layout,
                max_steps=max_steps,
                episodes=evaluation_episodes,
                seed=evaluation_seed,
            )
            evaluation_success = float(evaluation["success_rate"])
            is_best = evaluation_success > best_evaluation_success
            if is_best:
                best_evaluation_success = evaluation_success
                best_evaluation_episode = episode + 1
            evaluation_record: dict[str, float | int | bool] = {
                "training_episode": episode + 1,
                **evaluation,
                "is_best": is_best,
            }
            evaluation_history.append(evaluation_record)
            if is_best:
                agent.save(
                    checkpoint_path,
                    metadata={
                        **base_metadata,
                        "checkpoint_role": "best_greedy_evaluation",
                        "selected_at_training_episode": episode + 1,
                        "greedy_evaluation": evaluation_record,
                    },
                )
            if evaluation_progress:
                evaluation_progress(episode + 1, evaluation_success, is_best)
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
        "loss_updates": total_loss_updates,
        "updates": agent.updates,
        "history": metrics_history,
        "evaluation_history": evaluation_history,
        "best_evaluation_success_rate": best_evaluation_success,
        "best_evaluation_episode": best_evaluation_episode,
        "best_checkpoint_path": str(checkpoint_path),
        "last_checkpoint_path": str(_last_checkpoint_path(checkpoint_path)),
    }
    last_metadata = {
        **base_metadata,
        "checkpoint_role": "final_training_state",
        "metrics": agent.training_metrics,
    }
    agent.save(_last_checkpoint_path(checkpoint_path), metadata=last_metadata)
    return agent
