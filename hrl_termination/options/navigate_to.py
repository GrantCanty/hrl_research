"""
Scripted NavigateTo(colour) option using BFS shortest-path planning.

This is the "clean, controlled first pass" intra-option policy described
in the proposal. The agent uses BFS from its current (x, y, dir) to the
target key's position, converting the path into MiniGrid primitive actions.

Reference: hrl_report.tex Section 8.1 — Environment Specification.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from hrl_termination.options.base_option import Option


# MiniGrid action constants
class Actions:
    LEFT = 0      # Turn left
    RIGHT = 1     # Turn right
    FORWARD = 2   # Move forward
    PICKUP = 3    # Pick up object
    DROP = 4      # Drop object
    TOGGLE = 5    # Toggle / interact
    DONE = 6      # Not used


# Direction vectors: 0=right, 1=down, 2=left, 3=up
DIR_TO_VEC = {
    0: (1, 0),   # right
    1: (0, 1),   # down
    2: (-1, 0),  # left
    3: (0, -1),  # up
}


class NavigateToOption(Option):
    """
    Scripted option that navigates to a coloured key using BFS.

    The option computes the shortest path from the agent's current position
    to the target key, then converts it into a sequence of primitive
    MiniGrid actions (turn_left, turn_right, move_forward, pick_up).

    Parameters
    ----------
    target_color : str
        The colour of the key to navigate to (e.g., "red").
    """

    def __init__(self, target_color: str):
        self._target_color = target_color
        self._cached_path: Optional[List[Tuple[int, int]]] = None
        self._path_index: int = 0
        self._steps_executed: int = 0

    @property
    def target_goal(self) -> str:
        return self._target_color

    @property
    def name(self) -> str:
        return f"NavigateTo({self._target_color})"

    def reset(self) -> None:
        """Clear cached path when option is (re)started."""
        self._cached_path = None
        self._path_index = 0
        self._steps_executed = 0

    def initiation_set(self, state: dict) -> bool:
        """Available from any state (always True)."""
        return True

    def policy(self, state: dict) -> int:
        """
        Select the next primitive action using BFS path planning.

        State space: (x, y, direction) — we plan in (x, y) and convert
        to rotation + forward actions.
        """
        agent_pos = state["agent_pos"]
        agent_dir = state["agent_dir"]
        key_positions = state["key_positions"]
        walkable = state["walkable"]

        target_pos = key_positions.get(self._target_color)

        # If carrying a different key than our target, drop it first
        carrying = state.get("carrying")
        if carrying is not None and carrying != self._target_color:
            return Actions.DROP

        if target_pos is None:
            # Key doesn't exist or has been picked up — do nothing
            return Actions.DONE

        # If we're adjacent to the key and facing it → pick up
        if self._is_facing_and_adjacent(agent_pos, agent_dir, target_pos):
            return Actions.PICKUP

        # Compute BFS path if not cached or if we've deviated
        if self._cached_path is None or self._path_index >= len(self._cached_path):
            self._cached_path = self._bfs_path(agent_pos, target_pos, walkable)
            self._path_index = 0

        if self._cached_path is None or len(self._cached_path) == 0:
            # No path found — stay put (shouldn't happen in valid grids)
            return Actions.FORWARD

        # If we've strayed from the path, recompute
        if self._path_index < len(self._cached_path):
            next_pos = self._cached_path[self._path_index]
            if agent_pos == next_pos:
                self._path_index += 1
                if self._path_index >= len(self._cached_path):
                    # Reached end of path → face the key and pick up
                    return self._turn_toward(agent_pos, agent_dir, target_pos)
                next_pos = self._cached_path[self._path_index]

            # Determine action to move toward next_pos
            action = self._action_toward(agent_pos, agent_dir, next_pos)
            if action == Actions.FORWARD:
                self._path_index += 1
            self._steps_executed += 1
            return action

        return Actions.FORWARD

    def termination(self, state: dict) -> float:
        """
        Natural termination: terminates when the target key has been picked up
        (agent is carrying it), when a pickup of it was rejected because the
        order no longer wants it, or when the agent is at the key's position.
        """
        carrying = state.get("carrying")
        if carrying == self._target_color:
            return 1.0

        # The key was reached and grabbed, but the environment refused the
        # pickup and put it back down; retrying would loop for ever, so hand
        # the decision back to the meta-policy.
        if state.get("wrong_pickup") == self._target_color:
            return 1.0

        agent_pos = state["agent_pos"]
        key_positions = state["key_positions"]
        target_pos = key_positions.get(self._target_color)

        if target_pos is None:
            # Key has been picked up / removed — terminate
            return 1.0

        if agent_pos == target_pos:
            return 1.0

        return 0.0

    @property
    def steps_executed(self) -> int:
        """Number of steps taken since this option was last reset."""
        return self._steps_executed

    # ------------------------------------------------------------------
    # BFS path planning
    # ------------------------------------------------------------------

    @staticmethod
    def _bfs_path(
        start: Tuple[int, int],
        goal: Tuple[int, int],
        walkable: np.ndarray,
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Compute the shortest path from start to goal on the grid.

        Parameters
        ----------
        start : (x, y)
        goal : (x, y)
        walkable : 2D bool array, True = passable cell.

        Returns
        -------
        List of (x, y) positions from start (exclusive) to goal (inclusive),
        or None if no path exists.
        """
        if start == goal:
            return []

        w, h = walkable.shape
        queue = deque([(start, [])])
        visited = {start}

        while queue:
            (cx, cy), path = queue.popleft()

            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = cx + dx, cy + dy
                if (
                    0 <= nx < w
                    and 0 <= ny < h
                    and (nx, ny) not in visited
                    and walkable[nx, ny]
                ):
                    new_path = path + [(nx, ny)]
                    if (nx, ny) == goal:
                        return new_path
                    visited.add((nx, ny))
                    queue.append(((nx, ny), new_path))

        return None  # No path found

    @staticmethod
    def bfs_distance(
        start: Tuple[int, int],
        goal: Tuple[int, int],
        walkable: np.ndarray,
    ) -> int:
        """
        Compute the BFS shortest-path distance.

        Returns the number of grid steps, or a large number if unreachable.
        """
        path = NavigateToOption._bfs_path(start, goal, walkable)
        if path is None:
            return 9999  # Unreachable sentinel
        return len(path)

    # ------------------------------------------------------------------
    # Action conversion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _action_toward(
        agent_pos: Tuple[int, int],
        agent_dir: int,
        target_pos: Tuple[int, int],
    ) -> int:
        """
        Determine the primitive action to move from agent_pos toward target_pos.

        If the agent is facing the target, move forward.
        Otherwise, turn toward the target.
        """
        dx = target_pos[0] - agent_pos[0]
        dy = target_pos[1] - agent_pos[1]

        # Determine the required facing direction
        if abs(dx) >= abs(dy):
            required_dir = 0 if dx > 0 else 2  # right or left
        else:
            required_dir = 1 if dy > 0 else 3  # down or up

        # More precise: use the actual next-step direction
        if dx == 1 and dy == 0:
            required_dir = 0
        elif dx == -1 and dy == 0:
            required_dir = 2
        elif dx == 0 and dy == 1:
            required_dir = 1
        elif dx == 0 and dy == -1:
            required_dir = 3

        if agent_dir == required_dir:
            return Actions.FORWARD

        # Determine turn direction (shortest rotation)
        diff = (required_dir - agent_dir) % 4
        if diff == 1:
            return Actions.RIGHT
        elif diff == 3:
            return Actions.LEFT
        else:
            # diff == 2 → turn either way, pick right
            return Actions.RIGHT

    @staticmethod
    def _turn_toward(
        agent_pos: Tuple[int, int],
        agent_dir: int,
        target_pos: Tuple[int, int],
    ) -> int:
        """Turn to face the target position (for pick-up)."""
        dx = target_pos[0] - agent_pos[0]
        dy = target_pos[1] - agent_pos[1]

        if dx == 1:
            required_dir = 0
        elif dx == -1:
            required_dir = 2
        elif dy == 1:
            required_dir = 1
        elif dy == -1:
            required_dir = 3
        else:
            return Actions.FORWARD  # Already at position

        if agent_dir == required_dir:
            return Actions.PICKUP

        diff = (required_dir - agent_dir) % 4
        if diff == 1:
            return Actions.RIGHT
        elif diff == 3:
            return Actions.LEFT
        else:
            return Actions.RIGHT

    @staticmethod
    def _is_facing_and_adjacent(
        agent_pos: Tuple[int, int],
        agent_dir: int,
        target_pos: Tuple[int, int],
    ) -> bool:
        """Check if the agent is adjacent to the target and facing it."""
        dir_vec = DIR_TO_VEC[agent_dir]
        front_pos = (agent_pos[0] + dir_vec[0], agent_pos[1] + dir_vec[1])
        return front_pos == target_pos
