"""Training loop for a flat, goal-conditioned primitive-action DQN baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Tuple

from hrl_termination.agents.goal_conditioned_dqn import (
    GoalConditionedDQN,
    Transition,
    valid_action_mask,
)
from hrl_termination.agents.shaping import (
    ActionDistanceOracle,
    STEP_PENALTY,
    compute_reward_shaping_distance,
    invalid_action_penalty,
    progress_reward,
    reward_shaping_description,
)
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv
from hrl_termination.envs.goal_change_generator import (
    ChangeFrequency,
    ChangeSeverity,
    TriggerMode,
)


def train_flat_dqn(
    *, grid_size: int = 13, num_keys: int = 6, layout: str = "four_rooms",
    key_placement: str = "uniform",
    episodes: int = 5_000, max_steps: int = 150, seed: int = 42,
    goal_change_mode: str = "fixed_step", goal_change_step: int = 20,
    goal_change_window: Tuple[int, int] = (10, 50),
    change_severity: str = "conflicting", num_switches: int = 1,
    feature_strategy: str = "none", reward_shaping_strategy: str = "manhattan",
    decay_fraction: float = 0.7,
    hidden_dim: int = 128, learning_rate: float = 1e-3,
    checkpoint_path: str | Path, device: str | None = None,
    progress: Callable[[int, float, float | None], None] | None = None,
    checkpoint_metadata: dict[str, object] | None = None,
) -> GoalConditionedDQN:
    """Train a flat policy that acts on the current external goal each step."""
    goal_change_config = {
        "mode": TriggerMode(goal_change_mode),
        "severity": ChangeSeverity(change_severity),
        "frequency": ChangeFrequency.SINGLE if num_switches == 1 else ChangeFrequency.MULTI,
        "fixed_change_step": goal_change_step,
        "random_window": goal_change_window,
        "max_switches": num_switches,
    }
    env = DynamicGoalEnv(
        grid_size=grid_size,
        num_keys=num_keys,
        layout=layout,
        key_placement=key_placement,
        max_steps=max_steps,
        goal_change_config=goal_change_config,
        seed=seed,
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
        initial_goal = env.goal_colors[episode % len(env.goal_colors)]
        env.reset(seed=seed + episode, options={"initial_goal": initial_goal})
        state = env.get_grid_state()
        action_oracle = (
            ActionDistanceOracle(env.current_goal)
            if reward_shaping_strategy == "bfs_action_oracle" else None
        )
        success = False
        loss = None
        episode_environment_return = 0.0
        episode_shaped_return = 0.0
        episode_steps = 0

        for _ in range(max_steps):
            current_goal = env.current_goal
            if action_oracle is not None and action_oracle.target_goal != current_goal:
                action_oracle = ActionDistanceOracle(current_goal)
            old_distance = (
                action_oracle.distance(state)
                if action_oracle is not None
                else compute_reward_shaping_distance(
                    state, current_goal, reward_shaping_strategy, grid_size
                )
            )
            epsilon = max(0.05, 1.0 - episode / (episodes * decay_fraction))
            action = agent.act(state, current_goal, epsilon=epsilon)

            _, reward, terminated, truncated, info = env.step(action)
            next_state = env.get_grid_state()
            next_goal = env.current_goal
            success = terminated and reward > 0

            transition_progress_reward = 0.0
            if next_goal == current_goal:
                new_distance = (
                    action_oracle.distance(next_state)
                    if action_oracle is not None
                    else compute_reward_shaping_distance(
                        next_state, next_goal, reward_shaping_strategy, grid_size
                    )
                )
                transition_progress_reward = progress_reward(old_distance, new_distance)
            shaped_reward = (
                float(reward)
                + transition_progress_reward
                - STEP_PENALTY
                + invalid_action_penalty(action, state, next_state)
            )
            agent.add(Transition(
                state=agent.encode(state, current_goal),
                action=action,
                reward=shaped_reward,
                next_state=agent.encode(next_state, next_goal),
                done=success,
                next_valid_action_mask=valid_action_mask(next_state),
            ))
            loss = agent.update()
            if loss is not None:
                last_update_loss = loss
            if agent.updates and agent.updates % 250 == 0:
                agent.sync_target()
            episode_environment_return += float(reward)
            episode_shaped_return += shaped_reward
            episode_steps += 1
            state = next_state
            if action_oracle is not None and next_goal != current_goal:
                action_oracle = ActionDistanceOracle(next_goal)
            if terminated or truncated:
                break

        recent_success.append(float(success))
        if len(recent_success) > 100:
            recent_success.pop(0)
        total_successes += int(success)
        total_environment_return += episode_environment_return
        total_shaped_return += episode_shaped_return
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
