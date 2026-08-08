"""Training loop for a flat, goal-conditioned primitive-action DQN baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Tuple

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN, Transition
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv
from hrl_termination.envs.goal_change_generator import (
    ChangeFrequency,
    ChangeSeverity,
    TriggerMode,
)


def _distance_to_goal(state: dict, goal: str) -> int:
    """Manhattan distance used only for the provisional training signal."""
    target = state["key_positions"].get(goal)
    if target is None:
        return 0
    agent = state["agent_pos"]
    return abs(agent[0] - target[0]) + abs(agent[1] - target[1])


def train_flat_dqn(
    *, grid_size: int = 13, num_keys: int = 4, layout: str = "four_rooms",
    episodes: int = 5_000, max_steps: int = 150, seed: int = 42,
    goal_change_mode: str = "fixed_step", goal_change_step: int = 20,
    goal_change_window: Tuple[int, int] = (10, 50),
    change_severity: str = "conflicting", num_switches: int = 1,
    checkpoint_path: str | Path, device: str | None = None,
    progress: Callable[[int, float, float | None], None] | None = None,
) -> GoalConditionedDQN:
    """Train a flat policy that acts on the current external goal each step.

    Unlike an option policy, this agent has no active option target and no
    termination decision. A goal change is simply part of its next state:
    ``Q(s_t, g_t, a) -> Q(s_{t+1}, g_{t+1}, ·)``.

    Research assumptions (to revisit): this uses the same provisional
    distance-progress shaping as the traversal learner. Shaping is suppressed
    on goal-change transitions because distances to two different objectives
    must not be compared directly. Replace or ablate this heuristic before
    final experiments.
    """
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
        max_steps=max_steps,
        goal_change_config=goal_change_config,
        seed=seed,
    )
    agent = GoalConditionedDQN(env.goal_colors, grid_size, seed=seed, device=device)
    recent_success: list[float] = []

    for episode in range(episodes):
        # Balance starting goals. Goal changes then expose the policy to the
        # remaining targets from intermediate positions as well.
        initial_goal = env.goal_colors[episode % len(env.goal_colors)]
        env.reset(seed=seed + episode, options={"initial_goal": initial_goal})
        state = env.get_grid_state()
        success = False
        loss = None

        for _ in range(max_steps):
            current_goal = env.current_goal
            old_distance = _distance_to_goal(state, current_goal)
            epsilon = max(0.05, 1.0 - episode / (episodes * 0.7))
            action = agent.act(state, current_goal, epsilon=epsilon)

            _, reward, terminated, truncated, info = env.step(action)
            next_state = env.get_grid_state()
            next_goal = env.current_goal
            success = terminated and reward > 0

            # Do not compare pre- and post-change distances: they refer to
            # different objectives. The environmental reward remains intact.
            progress_reward = 0.0
            if next_goal == current_goal:
                progress_reward = 0.15 * (
                    old_distance - _distance_to_goal(next_state, next_goal)
                )
            shaped_reward = float(reward) + progress_reward - 0.01
            done = terminated or truncated
            agent.add(Transition(
                agent.encode(state, current_goal),
                action,
                shaped_reward,
                agent.encode(next_state, next_goal),
                done,
            ))
            loss = agent.update()
            if agent.updates and agent.updates % 250 == 0:
                agent.sync_target()
            state = next_state
            if done:
                break

        recent_success.append(float(success))
        if len(recent_success) > 100:
            recent_success.pop(0)
        if progress and ((episode + 1) % 100 == 0 or episode == 0):
            progress(episode + 1, sum(recent_success) / len(recent_success), loss)

    env.close()
    agent.save(checkpoint_path)
    return agent
