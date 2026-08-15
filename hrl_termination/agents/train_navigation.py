"""Training loop for the goal-conditioned navigation skill."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN, Transition
from hrl_termination.agents.shaping import compute_shaping_distance
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv


def train_navigation_dqn(
    *, grid_size: int = 8, num_keys: int = 4, episodes: int = 2_000,
    layout: str = "open", max_steps: int = 100, seed: int = 42,
    shaping_strategy: str = "no_change", decay_fraction: float = 0.7,
    hidden_dim: int = 128, learning_rate: float = 1e-3,
    checkpoint_path: str | Path, device: str | None = None,
    progress: Callable[[int, float, float | None], None] | None = None,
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
    )
    recent_success: list[float] = []
    for episode in range(episodes):
        _, _ = env.reset(seed=seed + episode)
        target = env.goal_colors[episode % len(env.goal_colors)]
        env.current_goal = target
        env.mission = f"pick up the {target} key"
        state = env.get_grid_state()
        done = False
        success = False
        loss = None
        episode_return = 0.0
        for _ in range(max_steps):
            old_distance = compute_shaping_distance(state, target, strategy=shaping_strategy, grid_size=grid_size)
            epsilon = max(0.05, 1.0 - episode / (episodes * decay_fraction))
            action = agent.act(state, target, epsilon=epsilon)
            _, reward, terminated, truncated, _ = env.step(action)
            next_state = env.get_grid_state()
            new_distance = compute_shaping_distance(next_state, target, strategy=shaping_strategy, grid_size=grid_size)
            success = next_state.get("carrying") == target or (terminated and reward > 0)
            shaped_reward = float(reward) + 0.15 * (old_distance - new_distance) - 0.01
            terminal = success or truncated
            agent.add(Transition(agent.encode(state, target), action, shaped_reward, agent.encode(next_state, target), terminal))
            loss = agent.update()
            if agent.updates and agent.updates % 250 == 0:
                agent.sync_target()
            episode_return += shaped_reward
            state = next_state
            done = terminal
            if done:
                break
        recent_success.append(float(success if done else False))
        if len(recent_success) > 100:
            recent_success.pop(0)
        if progress and ((episode + 1) % 100 == 0 or episode == 0):
            progress(episode + 1, sum(recent_success) / len(recent_success), loss)
    env.close()
    agent.save(checkpoint_path)
    return agent
