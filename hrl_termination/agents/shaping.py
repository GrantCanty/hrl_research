"""Centralized reward shaping distance calculations for RL agents.

Supports 4 shaping strategies:
1. `no_change`: Manhattan distance to the goal key.
2. `bfs`: Wall-aware BFS shortest-path distance to the goal key.
3. `doors_all4`: Sum of Manhattan distances from agent to all 4 room doorways.
4. `doors_correct`: Manhattan distance from agent to the optimal doorway leading toward goal room.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from hrl_termination.options.navigate_to import NavigateToOption


FOUR_ROOM_DOORS = [(6, 3), (6, 9), (3, 6), (9, 6)]

ROOM_DOOR_MAP: Dict[str, List[Tuple[int, int]]] = {
    "top_left": [(6, 3), (3, 6)],
    "top_right": [(6, 3), (9, 6)],
    "bottom_left": [(6, 9), (3, 6)],
    "bottom_right": [(6, 9), (9, 6)],
}


def _manhattan(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def get_room_for_pos(pos: Tuple[int, int], grid_size: int = 13) -> Optional[str]:
    """Determine room name from grid position."""
    mid_x, mid_y = grid_size // 2, grid_size // 2
    x, y = pos
    if 1 <= x <= mid_x - 1 and 1 <= y <= mid_y - 1:
        return "top_left"
    if mid_x + 1 <= x <= grid_size - 2 and 1 <= y <= mid_y - 1:
        return "top_right"
    if 1 <= x <= mid_x - 1 and mid_y + 1 <= y <= grid_size - 2:
        return "bottom_left"
    if mid_x + 1 <= x <= grid_size - 2 and mid_y + 1 <= y <= grid_size - 2:
        return "bottom_right"
    return None  # On a wall or doorway


def compute_shaping_distance(
    state: Dict,
    target_goal: str,
    strategy: str = "no_change",
    grid_size: int = 13,
) -> float:
    """Compute current shaping distance metric based on strategy.

    Parameters
    ----------
    state : dict
        Environment grid state containing agent_pos, key_positions, walkable, etc.
    target_goal : str
        Color name of the target key (e.g. "red").
    strategy : str
        One of "no_change", "bfs", "doors_all4", "doors_correct".
    grid_size : int
        Grid size for room geometry.
    """
    agent_pos: Tuple[int, int] = state["agent_pos"]
    key_pos: Optional[Tuple[int, int]] = state["key_positions"].get(target_goal)
    if key_pos is None:
        return 0.0

    if strategy == "no_change":
        return float(_manhattan(agent_pos, key_pos))

    elif strategy == "bfs":
        walkable: np.ndarray = state["walkable"]
        dist = NavigateToOption.bfs_distance(agent_pos, key_pos, walkable)
        return float(dist if dist < 9999 else _manhattan(agent_pos, key_pos))

    elif strategy == "doors_all4":
        total_dist = sum(_manhattan(agent_pos, door) for door in FOUR_ROOM_DOORS)
        return float(total_dist)

    elif strategy == "doors_correct":
        agent_room = get_room_for_pos(agent_pos, grid_size)
        goal_room = get_room_for_pos(key_pos, grid_size)

        # If agent is in the same room as the goal (or in doorway), target key directly
        if agent_room is None or agent_room == goal_room:
            return float(_manhattan(agent_pos, key_pos))

        # Agent is in a different room: pick door out of agent_room that minimizes total path
        candidate_doors = ROOM_DOOR_MAP.get(agent_room, FOUR_ROOM_DOORS)
        best_door = min(
            candidate_doors,
            key=lambda door: _manhattan(agent_pos, door) + _manhattan(door, key_pos)
        )
        return float(_manhattan(agent_pos, best_door))

    else:
        raise ValueError(f"Unknown shaping strategy: {strategy}")
