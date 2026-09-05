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
across them.  Two distance families live here:

* ``bfs_field`` / ``bfs_distance`` / ``nearest_item`` — grid-cell BFS over
  ``(x, y)``.  Kept for callers that want the cheap geometric signal.
* ``action_field`` / ``action_distance`` / ``nearest_item_actions`` — BFS over
  ``(x, y, dir)`` counting the primitive actions the agent actually pays
  (turn left, turn right, forward, pickup).  The value-based detectors and the
  ζ-based termination strategies use these, so ζ and the mismatch scores are
  in primitive actions rather than cells.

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


# ---------------------------------------------------------------------------
# Cached action-distance BFS over (x, y, dir)
# ---------------------------------------------------------------------------
#
# The agent pays *primitive actions* (turn left, turn right, forward, pickup),
# not grid cells.  A cell path of length d costs d forward moves plus one turn
# per change of heading plus the final pickup, so cell distance systematically
# under-charges movement — and it under-charges the *switch* leg more than the
# continue leg, because switching normally requires a reorientation.  The
# helpers below measure the same legs in primitive actions so that a
# deliberation cost ζ ("how many actions switching must save") is in the units
# the agent actually spends.
#
# Semantics match ``hrl_termination.agents.shaping.ActionDistanceOracle``:
# keys block movement, the distance is measured to a state that is adjacent to
# and facing the target cell, and the terminal ``pickup`` counts as one action.
# A state adjacent to and facing the target therefore has distance 1.

_ACTION_CACHE: Dict[
    Tuple[bytes, Tuple[int, int], Tuple[Tuple[int, int], ...]],
    Dict[Tuple[int, int, int], int],
] = {}
_ACTION_CACHE_MAX = 256

# MiniGrid heading order: 0=right, 1=down, 2=left, 3=up.
DIRECTION_VECTORS = ((1, 0), (0, 1), (-1, 0), (0, -1))

# An action route is at most the cell route plus one turn per forward move,
# but the realistic worst case on a four-rooms grid is the cell diameter plus
# an initial turn, a turn at each doorway and the final turn + pickup.  Four
# extra actions keeps the detector normalisers in [0, 1] without flattening
# the useful part of the range.
ACTION_NORMALIZER_SLACK = 4.0


def action_normalizer(state: dict) -> float:
    """Distance normaliser for action-unit detectors.

    The cell-diameter normaliser plus :data:`ACTION_NORMALIZER_SLACK` for the
    turns and the pickup that a cell route never charges.
    """
    return normalizer(state) + ACTION_NORMALIZER_SLACK


def key_obstacles(state: dict) -> Tuple[Tuple[int, int], ...]:
    """Return the cells occupied by keys, which block movement.

    ``key_cells`` is the live map maintained by the environment; ``key_positions``
    is the original placement and is the only map older callers supply.
    """
    cells = state.get("key_cells")
    if cells is None:
        cells = state.get("key_positions", {})
    return tuple(sorted((int(p[0]), int(p[1])) for p in cells.values()))


def action_field(
    target: Tuple[int, int],
    walkable: np.ndarray,
    blocked: Tuple[Tuple[int, int], ...] = (),
) -> Dict[Tuple[int, int, int], int]:
    """Primitive-action distances to picking up the object at ``target``.

    Reverse BFS over ``(x, y, dir)``: every state adjacent to and facing
    ``target`` is seeded at 1 (the ``pickup`` action), then turns and forward
    moves are expanded backwards.  Memoised on the layout, the blocked cells
    and the target, because the detectors evaluate several legs per primitive
    step from the same handful of targets.
    """
    target = (int(target[0]), int(target[1]))
    blocked = tuple(sorted(blocked))
    key = (walkable.tobytes(), target, blocked)
    cached = _ACTION_CACHE.get(key)
    if cached is not None:
        return cached

    width, height = walkable.shape
    blocked_set = set(blocked)

    def passable(x: int, y: int) -> bool:
        return (
            0 <= x < width
            and 0 <= y < height
            and bool(walkable[x, y])
            and (x, y) not in blocked_set
        )

    dist: Dict[Tuple[int, int, int], int] = {}
    queue: deque = deque()
    tx, ty = target
    for direction, (dx, dy) in enumerate(DIRECTION_VECTORS):
        px, py = tx - dx, ty - dy
        if passable(px, py):
            dist[(px, py, direction)] = 1
            queue.append((px, py, direction))

    while queue:
        x, y, direction = queue.popleft()
        next_dist = dist[(x, y, direction)] + 1

        # Predecessors of a turn: the same cell with an adjacent heading.
        for pred_dir in ((direction + 1) % 4, (direction - 1) % 4):
            pred = (x, y, pred_dir)
            if pred not in dist:
                dist[pred] = next_dist
                queue.append(pred)

        # Predecessor of a forward move: one cell back along this heading.
        dx, dy = DIRECTION_VECTORS[direction]
        px, py = x - dx, y - dy
        pred = (px, py, direction)
        if passable(px, py) and pred not in dist:
            dist[pred] = next_dist
            queue.append(pred)

    if len(_ACTION_CACHE) >= _ACTION_CACHE_MAX:
        _ACTION_CACHE.clear()
    _ACTION_CACHE[key] = dist
    return dist


def action_distance(
    agent_pos: Tuple[int, int],
    agent_dir: Optional[int],
    target_pos: Tuple[int, int],
    walkable: np.ndarray,
    blocked: Tuple[Tuple[int, int], ...] = (),
) -> int:
    """Primitive actions needed to pick up the object at ``target_pos``.

    ``agent_dir`` may be ``None``, which returns the best of the four headings.
    That is the right convention for a leg that *starts at a key cell*: the
    agent arrives there facing the key it just collected, and which heading
    that was depends on the route it took, so the leg is charged its cheapest
    heading.  This under-charges the reorientation on such legs by at most one
    turn, and it under-charges continue and switch legs alike.

    ``blocked`` are cells that keys occupy; they are impassable, exactly as in
    :class:`~hrl_termination.agents.shaping.ActionDistanceOracle`.  The agent's
    own cell is always treated as free — the agent is standing there.  Returns
    :data:`UNREACHABLE` when no route exists.
    """
    if agent_pos is None or target_pos is None:
        return UNREACHABLE
    agent_pos = (int(agent_pos[0]), int(agent_pos[1]))
    target_pos = (int(target_pos[0]), int(target_pos[1]))
    if agent_pos == target_pos:
        return 0
    blocked = tuple(c for c in blocked if c != agent_pos)
    field = action_field(target_pos, walkable, blocked)
    if agent_dir is None:
        best = min(
            (field.get((agent_pos[0], agent_pos[1], d), UNREACHABLE) for d in range(4)),
            default=UNREACHABLE,
        )
        return best
    return field.get((agent_pos[0], agent_pos[1], int(agent_dir)), UNREACHABLE)


def nearest_item_actions(
    origin: Tuple[int, int],
    origin_dir: Optional[int],
    items: List[str],
    key_positions: Dict[str, Tuple[int, int]],
    walkable: np.ndarray,
    blocked: Tuple[Tuple[int, int], ...] = (),
) -> Tuple[Optional[str], int]:
    """Action-distance counterpart of :func:`nearest_item`.

    Returns ``(colour, actions)`` for the item of ``items`` that is cheapest to
    collect from ``(origin, origin_dir)``.  ``origin_dir=None`` means "best over
    the four headings"; see :func:`action_distance`.  Items whose key is no
    longer on the floor are skipped, and ``(None, UNREACHABLE)`` is returned
    when nothing in ``items`` is reachable.
    """
    best_color: Optional[str] = None
    best_dist = UNREACHABLE
    if origin is None:
        return best_color, best_dist
    for color in items:
        pos = key_positions.get(color)
        if pos is None:
            continue
        d = action_distance(origin, origin_dir, pos, walkable, blocked)
        if d < best_dist:
            best_dist = d
            best_color = color
    return best_color, best_dist
