"""
Shared helpers for objective-aware signals under a *set-valued* objective.

The single-goal track (:class:`~hrl_termination.envs.dynamic_goal_env.DynamicGoalEnv`)
exposes exactly one active goal colour, so ``M(s, o, g)`` compares the option's
target against that colour.  The multi-item track
(:class:`~hrl_termination.envs.multi_item_env.MultiItemEnv`) instead exposes an
*unordered* set of outstanding items in ``state["unfulfilled_order"]``: picking
up **any** item of that set makes progress.  The objective is therefore the set,
not its first element, and the detectors/termination strategies must reason
against "the nearest still-required item" rather than a single colour.

This module holds the small amount of geometry shared by all four detectors and
by the value-based termination strategies so the semantics stay identical
across them.

Collected keys are deleted from ``key_positions`` by ``MultiItemEnv``; a colour
missing from ``key_positions`` is therefore treated as gone (unreachable), which
matches the pre-existing single-goal convention of returning maximum mismatch.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

UNREACHABLE = 9999


# ---------------------------------------------------------------------------
# Cached BFS
# ---------------------------------------------------------------------------

_BFS_CACHE: Dict[Tuple[bytes, Tuple[int, int]], Dict[Tuple[int, int], int]] = {}
_BFS_CACHE_MAX = 512


def bfs_field(start: Tuple[int, int], walkable: np.ndarray) -> Dict[Tuple[int, int], int]:
    """Single-source BFS distances from ``start`` over the walkable grid.

    Results are memoised on ``(walkable, start)`` because the multi-item
    diagnostics evaluate four detectors at every primitive step, all of which
    need distances from the same handful of source cells.
    """
    key = (walkable.tobytes(), (int(start[0]), int(start[1])))
    cached = _BFS_CACHE.get(key)
    if cached is not None:
        return cached

    width, height = walkable.shape
    dist: Dict[Tuple[int, int], int] = {(int(start[0]), int(start[1])): 0}
    queue = deque([(int(start[0]), int(start[1]))])
    while queue:
        x, y = queue.popleft()
        d = dist[(x, y)] + 1
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < width
                and 0 <= ny < height
                and walkable[nx, ny]
                and (nx, ny) not in dist
            ):
                dist[(nx, ny)] = d
                queue.append((nx, ny))

    if len(_BFS_CACHE) >= _BFS_CACHE_MAX:
        _BFS_CACHE.clear()
    _BFS_CACHE[key] = dist
    return dist


def bfs_distance(
    start: Tuple[int, int], goal: Tuple[int, int], walkable: np.ndarray
) -> int:
    """Grid-cell BFS distance, or :data:`UNREACHABLE` when no route exists."""
    if start is None or goal is None:
        return UNREACHABLE
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if start == goal:
        return 0
    return bfs_field(start, walkable).get(goal, UNREACHABLE)


# ---------------------------------------------------------------------------
# Objective helpers
# ---------------------------------------------------------------------------

def unfulfilled_objective(state: dict) -> Optional[List[str]]:
    """Return the set-valued objective, or ``None`` in the single-goal track.

    ``None`` (key absent) means "this is a single-goal episode"; an empty list
    means "the multi-item order is already complete".
    """
    if "unfulfilled_order" not in state:
        return None
    return list(state.get("unfulfilled_order") or [])


def normalizer(state: dict) -> float:
    """Distance normaliser shared by every detector (interior grid diameter)."""
    return max(
        1.0,
        float((state.get("width", 13) - 2) + (state.get("height", 13) - 2)),
    )


def nearest_item(
    origin: Tuple[int, int],
    items: List[str],
    key_positions: Dict[str, Tuple[int, int]],
    walkable: np.ndarray,
) -> Tuple[Optional[str], int]:
    """Return ``(colour, distance)`` of the closest reachable item to ``origin``.

    Items whose key is no longer on the floor are skipped.  ``(None, UNREACHABLE)``
    is returned when nothing in ``items`` is reachable.
    """
    best_color: Optional[str] = None
    best_dist = UNREACHABLE
    if origin is None:
        return best_color, best_dist
    field = bfs_field((int(origin[0]), int(origin[1])), walkable)
    for color in items:
        pos = key_positions.get(color)
        if pos is None:
            continue
        pos = (int(pos[0]), int(pos[1]))
        d = 0 if pos == (int(origin[0]), int(origin[1])) else field.get(pos, UNREACHABLE)
        if d < best_dist:
            best_dist = d
            best_color = color
    return best_color, best_dist
