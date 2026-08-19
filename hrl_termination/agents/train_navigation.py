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


def train_navigation_dqn(
    *, grid_size: int = 8, num_keys: int = 4, episodes: int = 2_000,
    layout: str = "open", max_steps: int = 100, seed: int = 42,
    feature_strategy: str = "none", reward_shaping_strategy: str = "manhattan",
    decay_fraction: float = 0.7,
    hidden_dim: int = 128, learning_rate: float = 1e-3,
    checkpoint_path: str | Path, device: str | None = None,
    progress: Callable[[int, float, float | None], None] | None = None,
    checkpoint_metadata: dict[str, object] | None = None,
) -> GoalConditionedDQN:
    """Train on stationary, randomly sampled subgoals with progress shaping."""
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
            metrics_history.append({
                "episode": episode + 1,
                "recent_success_rate": recent_success_rate,
                "last_loss": last_update_loss,
            })
            if progress:
                progress(episode + 1, recent_success_rate, loss)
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
        "updates": agent.updates,
        "history": metrics_history,
    }
    metadata = dict(checkpoint_metadata or {})
    metadata["reward_shaping_description"] = reward_shaping_description(reward_shaping_strategy)
    metadata["metrics"] = agent.training_metrics
    agent.save(checkpoint_path, metadata=metadata)
    return agent
