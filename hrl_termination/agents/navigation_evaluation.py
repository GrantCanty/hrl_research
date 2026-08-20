"""Diagnostics for greedy evaluation of the primitive navigation policy."""

from __future__ import annotations

from typing import Dict

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
from hrl_termination.agents.shaping import ActionDistanceOracle, invalid_action_penalty
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv


ROOM_NAMES = ("top_left", "top_right", "bottom_left", "bottom_right")
POSITION_NAMES = (*ROOM_NAMES, "doorway", "open_room")
RELATION_NAMES = ("same_room", "adjacent_room", "diagonal_room", "doorway_start")
ACTION_NAMES = ("left", "right", "forward", "pick_up", "drop")
ADJACENT_ROOM_PAIRS = {
    frozenset(("top_left", "top_right")),
    frozenset(("top_left", "bottom_left")),
    frozenset(("top_right", "bottom_right")),
    frozenset(("bottom_left", "bottom_right")),
}


def target_relation(state: dict, target: str) -> str:
    """Classify the target room relative to the initial agent room."""
    if state.get("layout") == "open":
        return "same_room"
    agent_room = state["agent_room"]
    target_room = state["goal_rooms"][target]
    if agent_room is None:
        return "doorway_start"
    if agent_room == target_room:
        return "same_room"
    if frozenset((agent_room, target_room)) in ADJACENT_ROOM_PAIRS:
        return "adjacent_room"
    return "diagonal_room"


def _empty_group() -> Dict[str, int]:
    return {"episodes": 0, "successes": 0, "steps": 0, "success_steps": 0}


def _summarize_groups(groups: dict[str, Dict[str, int]]) -> dict[str, dict]:
    return {
        name: {
            "episodes": group["episodes"],
            "successes": group["successes"],
            "success_rate": (
                group["successes"] / group["episodes"]
                if group["episodes"] else None
            ),
            "mean_steps": (
                group["steps"] / group["episodes"]
                if group["episodes"] else None
            ),
            "mean_steps_on_success": (
                group["success_steps"] / group["successes"]
                if group["successes"] else None
            ),
        }
        for name, group in groups.items()
    }


def _state_signature(state: dict) -> tuple:
    return (
        tuple(state["agent_pos"]),
        int(state["agent_dir"]),
        state.get("carrying"),
        tuple(sorted(state.get("key_cells", {}).items())),
    )


def evaluate_navigation_policy(
    agent: GoalConditionedDQN,
    *,
    grid_size: int,
    num_keys: int,
    layout: str,
    max_steps: int,
    episodes: int = 100,
    seed: int = 100_000,
) -> dict[str, object]:
    """Evaluate greedily on fixed validation seeds with failure diagnostics."""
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
    by_relation = {name: _empty_group() for name in RELATION_NAMES}
    by_start_room = {name: _empty_group() for name in POSITION_NAMES}
    by_target_room = {name: _empty_group() for name in (*ROOM_NAMES, "open_room")}
    successes = 0
    total_steps = 0
    total_success_steps = 0
    oracle_eligible_steps = 0
    oracle_optimal_steps = 0
    invalid_actions = 0
    repeated_states = 0
    action_counts = {name: 0 for name in ACTION_NAMES}

    try:
        for episode in range(episodes):
            env.reset(seed=seed + episode)
            target = env.goal_colors[episode % len(env.goal_colors)]
            env.current_goal = target
            env.mission = f"pick up the {target} key"
            state = env.get_grid_state()
            relation = target_relation(state, target)
            if layout == "open":
                start_room = "open_room"
                target_room = "open_room"
            else:
                start_room = state["agent_room"] or "doorway"
                target_room = state["goal_rooms"][target]
            oracle = ActionDistanceOracle(target)
            visited = {_state_signature(state)}
            success = False

            for steps in range(1, max_steps + 1):
                old_distance = oracle.distance(state)
                action = agent.act(state, target, epsilon=0.0)
                action_counts[ACTION_NAMES[action]] += 1
                _, reward, terminated, truncated, _ = env.step(action)
                next_state = env.get_grid_state()
                new_distance = oracle.distance(next_state)

                if old_distance is not None and new_distance is not None:
                    oracle_eligible_steps += 1
                    oracle_optimal_steps += int(new_distance == old_distance - 1)
                invalid_actions += int(
                    invalid_action_penalty(action, state, next_state) < 0.0
                )
                signature = _state_signature(next_state)
                repeated_states += int(signature in visited)
                visited.add(signature)
                state = next_state

                if terminated or truncated:
                    success = terminated and reward > 0
                    break

            successes += int(success)
            total_steps += steps
            total_success_steps += steps if success else 0
            for group in (
                by_relation[relation],
                by_start_room[start_room],
                by_target_room[target_room],
            ):
                group["episodes"] += 1
                group["successes"] += int(success)
                group["steps"] += steps
                group["success_steps"] += steps if success else 0
    finally:
        env.close()

    return {
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes,
        "mean_steps": total_steps / episodes,
        "mean_steps_on_success": (
            total_success_steps / successes if successes else None
        ),
        "seed": seed,
        "by_target_relation": _summarize_groups(by_relation),
        "by_start_room": _summarize_groups(by_start_room),
        "by_target_room": _summarize_groups(by_target_room),
        "diagnostics": {
            "oracle_eligible_steps": oracle_eligible_steps,
            "oracle_optimal_steps": oracle_optimal_steps,
            "oracle_action_agreement_rate": (
                oracle_optimal_steps / oracle_eligible_steps
                if oracle_eligible_steps else None
            ),
            "invalid_action_rate": (
                invalid_actions / total_steps if total_steps else None
            ),
            "repeated_state_rate": (
                repeated_states / total_steps if total_steps else None
            ),
            "action_counts": action_counts,
        },
    }
