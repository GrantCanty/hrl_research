"""Navigation features and dense reward-shaping distances for DQN ablations.

Doorway distances are optional network inputs.  Manhattan or wall-aware BFS
distance to the requested key supplies the dense progress reward.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np


FEATURE_STRATEGIES = (
    "none", "doors_all4", "doors_correct",
    # Checkpoint-only feature encodings used before doorway coordinates.
    "doors_all4_distances", "doors_correct_distance",
)
REWARD_SHAPING_STRATEGIES = ("manhattan", "bfs")


def _manhattan(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def _bfs_distance(
    start: Tuple[int, int], goal: Tuple[int, int], walkable: np.ndarray
) -> int:
    """Return grid-cell BFS distance, or 9999 when no route exists."""
    if start == goal:
        return 0
    width, height = walkable.shape
    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        (x, y), distance = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < width
                and 0 <= ny < height
                and (nx, ny) not in visited
                and walkable[nx, ny]
            ):
                if (nx, ny) == goal:
                    return distance + 1
                visited.add((nx, ny))
                queue.append(((nx, ny), distance + 1))
    return 9999


def get_four_room_doors(grid_size: int) -> List[Tuple[int, int]]:
    """Return FourRooms doorway coordinates in the environment's order."""
    mid = grid_size // 2
    upper_or_left = mid // 2
    lower_or_right = mid + (grid_size - 1 - mid) // 2
    return [
        (mid, upper_or_left),
        (mid, lower_or_right),
        (upper_or_left, mid),
        (lower_or_right, mid),
    ]


def get_room_door_map(grid_size: int) -> Dict[str, List[Tuple[int, int]]]:
    """Return the doorways that leave each FourRooms room."""
    top, bottom, left, right = get_four_room_doors(grid_size)
    return {
        "top_left": [top, left],
        "top_right": [top, right],
        "bottom_left": [bottom, left],
        "bottom_right": [bottom, right],
    }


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


def compute_navigation_features(
    state: Dict,
    target_goal: str,
    strategy: str = "none",
    grid_size: int = 13,
) -> np.ndarray:
    """Return the requested normalised auxiliary navigation feature vector.

    Parameters
    ----------
    state : dict
        Environment grid state containing agent_pos, key_positions, walkable, etc.
    target_goal : str
        Color name of the target key (e.g. "red").
    strategy : str
        One of "none", "doors_all4", "doors_correct".  Legacy distance
        strategies are retained solely to evaluate older checkpoints.
    grid_size : int
        Grid size for room geometry.
    """
    if strategy not in FEATURE_STRATEGIES:
        raise ValueError(f"Unknown feature strategy: {strategy}")
    if strategy == "none":
        return np.empty(0, dtype=np.float32)

    agent_pos: Tuple[int, int] = state["agent_pos"]
    normalizer = max(1, grid_size - 1)

    if strategy == "doors_all4":
        # Fixed ordering: top, bottom, left, right.  Each doorway is supplied
        # as a signed relative coordinate so the policy receives direction as
        # well as distance.
        return np.asarray([
            coordinate
            for door in get_four_room_doors(grid_size)
            for coordinate in (
                (door[0] - agent_pos[0]) / normalizer,
                (door[1] - agent_pos[1]) / normalizer,
            )
        ], dtype=np.float32)

    if strategy == "doors_correct":
        key_pos: Optional[Tuple[int, int]] = state["key_positions"].get(target_goal)
        if key_pos is None:
            return np.zeros(2, dtype=np.float32)
        agent_room = get_room_for_pos(agent_pos, grid_size)
        goal_room = get_room_for_pos(key_pos, grid_size)
        if agent_room is None or agent_room == goal_room:
            waypoint = key_pos
        else:
            candidate_doors = get_room_door_map(grid_size).get(
                agent_room, get_four_room_doors(grid_size)
            )
            waypoint = min(
                candidate_doors,
                key=lambda door: _manhattan(agent_pos, door) + _manhattan(door, key_pos),
            )
        return np.asarray([
            (waypoint[0] - agent_pos[0]) / normalizer,
            (waypoint[1] - agent_pos[1]) / normalizer,
        ], dtype=np.float32)

    if strategy == "doors_all4_distances":
        distance_normalizer = max(1, 2 * (grid_size - 1))
        return np.asarray([
            _manhattan(agent_pos, door) / distance_normalizer
            for door in get_four_room_doors(grid_size)
        ], dtype=np.float32)

    if strategy == "doors_correct_distance":
        key_pos: Optional[Tuple[int, int]] = state["key_positions"].get(target_goal)
        if key_pos is None:
            return np.zeros(1, dtype=np.float32)
        agent_room = get_room_for_pos(agent_pos, grid_size)
        goal_room = get_room_for_pos(key_pos, grid_size)
        if agent_room is None or agent_room == goal_room:
            waypoint = key_pos
        else:
            candidate_doors = get_room_door_map(grid_size).get(
                agent_room, get_four_room_doors(grid_size)
            )
            waypoint = min(
                candidate_doors,
                key=lambda door: _manhattan(agent_pos, door) + _manhattan(door, key_pos),
            )
        return np.asarray([
            _manhattan(agent_pos, waypoint) / max(1, 2 * (grid_size - 1))
        ], dtype=np.float32)


def compute_reward_shaping_distance(
    state: Dict,
    target_goal: str,
    strategy: str = "manhattan",
    grid_size: int = 13,
) -> float:
    """Return Manhattan or wall-aware BFS distance for dense progress reward."""
    if strategy not in REWARD_SHAPING_STRATEGIES:
        raise ValueError(f"Unknown reward shaping strategy: {strategy}")
    agent_pos: Tuple[int, int] = state["agent_pos"]
    key_pos: Optional[Tuple[int, int]] = state["key_positions"].get(target_goal)
    if key_pos is None:
        return 0.0
    if strategy == "manhattan":
        return float(_manhattan(agent_pos, key_pos))
    distance = _bfs_distance(agent_pos, key_pos, state["walkable"])
    return float(distance if distance < 9999 else _manhattan(agent_pos, key_pos))


# Backwards-compatible import name for older callers.
compute_shaping_distance = compute_reward_shaping_distance
