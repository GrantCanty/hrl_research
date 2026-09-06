"""Navigation features and dense reward shaping for the DQN ablations.

Doorway coordinates are optional network inputs.  The Manhattan baseline uses
cell distance.  The BFS condition uses an action-aware shortest-path oracle:
it includes the agent direction, treats keys as obstacles, and counts the
final ``pick_up`` action.  This lets the reward distinguish a useful turn from
a wrong turn or collision.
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
# ``bfs`` is retained to read older configurations/checkpoints.  New training
# scripts deliberately use the explicit name below so results cannot be
# confused with the earlier cell-only BFS reward.
REWARD_SHAPING_STRATEGIES = ("manhattan", "bfs", "bfs_action_oracle")

PROGRESS_REWARD_SCALE = 0.15
STEP_PENALTY = 0.01
INVALID_ACTION_PENALTY = 0.05
_DIRECTION_VECTORS = ((1, 0), (0, 1), (-1, 0), (0, -1))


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


class ActionDistanceOracle:
    """Exact primitive-action distance to pick up one target key.

    The oracle is rebuilt only when the key layout changes (for example after
    a wrong key is picked up or dropped).  A table covers all position and
    orientation states, so reward calculation during an episode is a lookup,
    not a new BFS for every action.
    """

    def __init__(self, target_goal: str):
        self.target_goal = target_goal
        self._signature: tuple | None = None
        self._distances: dict[tuple[int, int, int], int] = {}

    @staticmethod
    def _key_cells(state: Dict) -> Dict[str, Tuple[int, int]]:
        # New states supply the current grid cells.  The fallback retains
        # compatibility with saved/legacy state dictionaries.
        return state.get("key_cells", state["key_positions"])

    def _ensure_distances(self, state: Dict) -> bool:
        key_cells = self._key_cells(state)
        target_pos = key_cells.get(self.target_goal)
        if target_pos is None:
            self._distances = {}
            return False

        blocked_keys = tuple(sorted(
            (color, tuple(pos)) for color, pos in key_cells.items()
        ))
        walkable = state["walkable"]
        signature = (target_pos, blocked_keys, walkable.tobytes())
        if signature == self._signature:
            return True
        self._signature = signature

        width, height = walkable.shape
        blocked_positions = {pos for _, pos in blocked_keys}

        def passable(pos: Tuple[int, int]) -> bool:
            x, y = pos
            return (
                0 <= x < width and 0 <= y < height
                and walkable[x, y] and pos not in blocked_positions
            )

        # A state adjacent to and facing the target needs exactly one action:
        # ``pick_up``.  Reverse BFS then gives the minimum primitive-action
        # count for every valid (position, direction) state.
        distances: dict[tuple[int, int, int], int] = {}
        queue: deque[tuple[int, int, int]] = deque()
        target_x, target_y = target_pos
        for direction, (dx, dy) in enumerate(_DIRECTION_VECTORS):
            position = (target_x - dx, target_y - dy)
            node = (position[0], position[1], direction)
            if passable(position):
                distances[node] = 1
                queue.append(node)

        while queue:
            x, y, direction = queue.popleft()
            next_distance = distances[(x, y, direction)] + 1

            # Reverse predecessors for left and right turns.
            for predecessor_direction in ((direction + 1) % 4, (direction - 1) % 4):
                predecessor = (x, y, predecessor_direction)
                if predecessor not in distances:
                    distances[predecessor] = next_distance
                    queue.append(predecessor)

            # Reverse predecessor for a forward move in this direction.
            dx, dy = _DIRECTION_VECTORS[direction]
            predecessor_position = (x - dx, y - dy)
            predecessor = (*predecessor_position, direction)
            if passable(predecessor_position) and predecessor not in distances:
                distances[predecessor] = next_distance
                queue.append(predecessor)

        self._distances = distances
        return True

    def distance(self, state: Dict) -> Optional[int]:
        """Return actions-to-success, or ``None`` if no valid plan exists."""
        if state.get("carrying") == self.target_goal:
            return 0
        # A carried wrong key must be dropped before a target pickup.  We do
        # not fabricate a plan through an unknown drop location.
        if state.get("carrying") is not None:
            return None
        if not self._ensure_distances(state):
            return None
        x, y = state["agent_pos"]
        return self._distances.get((x, y, int(state["agent_dir"])))

    def optimal_actions(self, state: Dict) -> Optional[Tuple[int, ...]]:
        """Return every primitive action that reduces exact distance by one.

        Multiple actions can be equally optimal, particularly when either
        turn begins a shortest route.  ``None`` means the oracle cannot label
        the state, such as while the agent carries a wrong key.
        """
        current_distance = self.distance(state)
        if current_distance is None:
            return None
        if current_distance == 0:
            return ()

        x, y = state["agent_pos"]
        direction = int(state["agent_dir"])
        optimal: list[int] = []
        candidates = (
            (0, (x, y, (direction - 1) % 4)),  # left
            (1, (x, y, (direction + 1) % 4)),  # right
        )
        for action, successor in candidates:
            if self._distances.get(successor) == current_distance - 1:
                optimal.append(action)

        dx, dy = _DIRECTION_VECTORS[direction]
        forward = (x + dx, y + dy, direction)
        if self._distances.get(forward) == current_distance - 1:
            optimal.append(2)

        # Distance one is precisely an adjacent, target-facing state; pickup
        # is the final optimal primitive action.
        if current_distance == 1:
            optimal.append(3)
        return tuple(optimal)


def invalid_action_penalty(action: int, state: Dict, next_state: Dict) -> float:
    """Return a penalty for a collision or unusable pick-up/drop action.

    Turns are intentionally excluded: even a turn that appears unhelpful may
    be the first action on an equally short route.  Forward is invalid when it
    leaves the agent in the same cell; interaction is invalid when carrying
    state does not change.
    """
    if action == 2 and state["agent_pos"] == next_state["agent_pos"]:
        return -INVALID_ACTION_PENALTY
    if action in (3, 4) and state.get("carrying") == next_state.get("carrying"):
        return -INVALID_ACTION_PENALTY
    return 0.0


def progress_reward(old_distance: Optional[float], new_distance: Optional[float]) -> float:
    """Turn an oracle/distance improvement into dense reward safely."""
    if old_distance is None or new_distance is None:
        return 0.0
    return PROGRESS_REWARD_SCALE * (old_distance - new_distance)


def reward_shaping_description(strategy: str) -> str:
    """Human-readable checkpoint metadata for the active shaping semantics."""
    if strategy == "bfs_action_oracle":
        base = "orientation-aware action-distance BFS oracle; keys block movement"
    elif strategy == "bfs":
        base = "legacy cell-only wall-aware BFS distance"
    elif strategy == "manhattan":
        base = "cell Manhattan distance"
    elif strategy != "bfs_action_oracle":
        raise ValueError(f"Unknown reward shaping strategy: {strategy}")
    return (
        f"{base}; progress scale={PROGRESS_REWARD_SCALE}; "
        f"step penalty={STEP_PENALTY}; invalid-action penalty={INVALID_ACTION_PENALTY}"
    )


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


def _cell_bfs_avoiding(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    walkable: np.ndarray,
    blocked: set,
) -> int:
    """Grid-cell BFS that treats ``blocked`` cells (keys on the floor) as walls.

    Returns 9999 when the goal cannot be reached without crossing a key.
    """
    if start == goal:
        return 0
    if goal in blocked:
        return 9999
    width, height = walkable.shape
    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        (x, y), distance = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (x + dx, y + dy)
            if (
                0 <= nxt[0] < width and 0 <= nxt[1] < height
                and nxt not in visited and walkable[nxt] and nxt not in blocked
            ):
                if nxt == goal:
                    return distance + 1
                visited.add(nxt)
                queue.append((nxt, distance + 1))
    return 9999


_WAYPOINT_ORACLES: Dict[str, "ActionDistanceOracle"] = {}


def select_correct_door(
    state: Dict,
    agent_pos: Tuple[int, int],
    key_pos: Tuple[int, int],
    candidate_doors: List[Tuple[int, int]],
    target_goal: str,
) -> Optional[Tuple[int, int]]:
    """Pick the doorway that actually lies on the shortest open route to the key.

    Keys on the floor block movement, so a doorway whose approach cell holds a
    key is a dead end even when it is the nearest by Manhattan distance.  Each
    door is scored as the cell distance from the agent to the door, avoiding
    keys, plus the primitive-action distance from the door to the target key
    with keys as obstacles (the same planner that produces the shaping
    reward), taking the best heading at the door.  Doors with an unreachable
    leg are skipped; ``None`` means no door leads to the key.
    """
    walkable = state["walkable"]
    key_cells = state.get("key_cells", state["key_positions"])
    blocked = {tuple(pos) for pos in key_cells.values()}
    oracle = _WAYPOINT_ORACLES.setdefault(target_goal, ActionDistanceOracle(target_goal))
    table = oracle._distances if oracle._ensure_distances(state) else {}

    best: Optional[Tuple[int, int]] = None
    best_score: Optional[int] = None
    for door in candidate_doors:
        door = tuple(door)
        to_door = _cell_bfs_avoiding(tuple(agent_pos), door, walkable, blocked)
        if to_door >= 9999:
            continue
        legs = [table.get((door[0], door[1], heading)) for heading in range(4)]
        legs = [leg for leg in legs if leg is not None]
        if not legs:
            continue
        score = to_door + min(legs)
        if best_score is None or score < best_score:
            best, best_score = door, score
    return best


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
        key_pos: Optional[Tuple[int, int]] = state.get(
            "key_cells", state["key_positions"]
        ).get(target_goal)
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
            # Blocked-aware: a key in front of the nearer door must not win.
            waypoint = select_correct_door(
                state, agent_pos, key_pos, candidate_doors, target_goal
            ) or key_pos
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
        key_pos: Optional[Tuple[int, int]] = state.get(
            "key_cells", state["key_positions"]
        ).get(target_goal)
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
            # Blocked-aware: a key in front of the nearer door must not win.
            waypoint = select_correct_door(
                state, agent_pos, key_pos, candidate_doors, target_goal
            ) or key_pos
        return np.asarray([
            _manhattan(agent_pos, waypoint) / max(1, 2 * (grid_size - 1))
        ], dtype=np.float32)


def compute_reward_shaping_distance(
    state: Dict,
    target_goal: str,
    strategy: str = "manhattan",
    grid_size: int = 13,
) -> float:
    """Return a legacy cell-distance reward signal.

    ``bfs_action_oracle`` requires :class:`ActionDistanceOracle`, because it
    models orientation and the exact currently occupied key cells.
    """
    if strategy not in REWARD_SHAPING_STRATEGIES:
        raise ValueError(f"Unknown reward shaping strategy: {strategy}")
    agent_pos: Tuple[int, int] = state["agent_pos"]
    key_pos: Optional[Tuple[int, int]] = state.get(
        "key_cells", state["key_positions"]
    ).get(target_goal)
    if key_pos is None:
        return 0.0
    if strategy == "manhattan":
        return float(_manhattan(agent_pos, key_pos))
    if strategy == "bfs_action_oracle":
        raise ValueError(
            "bfs_action_oracle must use ActionDistanceOracle, not a cell-distance helper"
        )
    distance = _bfs_distance(agent_pos, key_pos, state["walkable"])
    return float(distance if distance < 9999 else _manhattan(agent_pos, key_pos))


# Backwards-compatible import name for older callers.
compute_shaping_distance = compute_reward_shaping_distance
