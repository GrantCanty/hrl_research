"""Training loop for the goal-conditioned navigation skill."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN, Transition
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv


def train_navigation_dqn(
    *, grid_size: int = 8, num_keys: int = 4, episodes: int = 2_000,
    layout: str = "open", max_steps: int = 100, seed: int = 42,
    checkpoint_path: str | Path, device: str | None = None,
    progress: Callable[[int, float, float | None], None] | None = None,
) -> GoalConditionedDQN:
    """Train on stationary, randomly sampled subgoals with progress shaping.

    The task reward remains the environment reward.  The dense term is a
    distance-progress heuristic, included only to make this small sparse-reward
    environment practical to train from scratch.

    Research assumptions (to revisit): skills are trained with stationary
    subgoals and this shaping coefficient is provisional.  The current
    ``old_distance - new_distance`` term should be replaced by, or compared
    against, formally policy-invariant potential-based shaping
    ``gamma * Phi(s_next) - Phi(s)`` before producing final results.
    """
    env = DynamicGoalEnv(
        grid_size=grid_size, num_keys=num_keys, layout=layout,
        max_steps=max_steps,
        goal_change_config={"fixed_change_step": max_steps + 1}, seed=seed,
    )
    agent = GoalConditionedDQN(env.goal_colors, grid_size, seed=seed, device=device)
    recent_success: list[float] = []
    for episode in range(episodes):
        _, _ = env.reset(seed=seed + episode)
        target = env.goal_colors[episode % len(env.goal_colors)]
        # Research assumption (to revisit): train each option under its own
        # stationary intrinsic objective, then freeze it for termination tests.
        env.current_goal = target
        env.mission = f"pick up the {target} key"
        state = env.get_grid_state()
        done = False
        success = False
        loss = None
        episode_return = 0.0
        for _ in range(max_steps):
            before = state["key_positions"][target]
            old_distance = abs(state["agent_pos"][0] - before[0]) + abs(state["agent_pos"][1] - before[1])
            action = agent.act(state, target, epsilon=max(0.05, 1.0 - episode / (episodes * 0.7)))
            _, reward, terminated, truncated, _ = env.step(action)
            next_state = env.get_grid_state()
            target_pos = next_state["key_positions"].get(target)
            new_distance = 0 if target_pos is None else abs(next_state["agent_pos"][0] - target_pos[0]) + abs(next_state["agent_pos"][1] - target_pos[1])
            success = next_state.get("carrying") == target or (terminated and reward > 0)
            # Research assumption (to revisit): 0.15 and the step penalty are
            # provisional reward-shaping hyperparameters, not research claims.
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
