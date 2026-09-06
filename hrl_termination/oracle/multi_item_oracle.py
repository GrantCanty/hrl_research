"""Exact planner for collecting a *set* of items in the fewest primitive actions.

``MultiItemEnv``'s order is unordered: any permutation of the outstanding items
is admissible, and a collected key is removed from the floor so later legs may
walk through the cell it occupied.  Chaining single-target action distances
greedily ("always head for the nearest outstanding item") is therefore a
heuristic, not an optimum — nearest-neighbour on a set of three items can force
a backtrack that a different visiting order avoids.

This module plans the whole set at once.  The search runs over the augmented
state ``(x, y, dir, frozenset(remaining))`` with the four primitive actions the
agent actually pays (turn left, turn right, forward, pickup); ``pickup`` is legal
exactly when the cell the agent faces holds a remaining target, and it moves the
search to ``remaining - {item}``.  Every action costs one, so a breadth-first
sweep gives shortest action counts.

Obstacle semantics match
:class:`~hrl_termination.agents.shaping.ActionDistanceOracle` and
:func:`~hrl_termination.mismatch.multi_item.action_field`: walls come from
``state["walkable"]``, keys still on the floor block movement, and a key that is
not a target of this plan blocks it permanently.  A target's cell blocks only
while that target is still outstanding.

The sweep is run *backwards* from the "nothing left to collect" states, so one
build answers every query for the same layout and item placement: the per-step
cost of using this planner as a controller is a dictionary lookup.  A 13x13 grid
with three targets has 13 * 13 * 4 * 2**3 = 5408 augmented states, so a rebuild
is cheap even when it does happen.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

import numpy as np

from hrl_termination.mismatch.multi_item import DIRECTION_VECTORS, UNREACHABLE

# MiniGrid primitive actions.  ``done`` is a no-op and is how a plan stands
# still while it waits for an item to become collectable.
TURN_LEFT = 0
TURN_RIGHT = 1
FORWARD = 2
PICKUP = 3
WAIT = 6

# Order in which equally optimal first actions are preferred.  Any of them lies
# on a shortest plan, so this only fixes the tie-break; going straight before
# turning keeps the executed trajectory readable.
_ACTION_PREFERENCE = (FORWARD, TURN_LEFT, TURN_RIGHT, PICKUP)

_Node = Tuple[int, int, int, FrozenSet[str]]
_Signature = Tuple[bytes, Tuple[int, int], Tuple[Tuple[str, Tuple[int, int]], ...],
                   Tuple[Tuple[int, int], ...], Optional[Tuple[int, int]]]

_PLAN_CACHE: Dict[_Signature, "_CollectionPlan"] = {}
_PLAN_CACHE_MAX = 64


def live_key_cells(state: dict) -> Dict[str, Tuple[int, int]]:
    """Colours currently on the floor and the cells they occupy.

    ``key_cells`` is the live map the environment rebuilds each step;
    ``key_positions`` is the original placement and is the only map older state
    dictionaries carry.
    """
    cells = state.get("key_cells")
    if cells is None:
        cells = state.get("key_positions", {})
    return {color: (int(pos[0]), int(pos[1])) for color, pos in cells.items()}


def item_in_front(state: dict) -> Optional[str]:
    """Colour of the key in the cell the agent faces, if any."""
    ax, ay = (int(v) for v in state["agent_pos"])
    dx, dy = DIRECTION_VECTORS[int(state["agent_dir"])]
    front = (ax + dx, ay + dy)
    for color, pos in live_key_cells(state).items():
        if pos == front:
            return color
    return None


class _CollectionPlan:
    """Backwards action-distance map over ``(x, y, dir, remaining)``."""

    __slots__ = ("dist", "cell_item", "_walkable", "_static", "_free_cell", "_shape")

    def __init__(
        self,
        walkable: np.ndarray,
        item_cells: Tuple[Tuple[str, Tuple[int, int]], ...],
        static_blocked: Tuple[Tuple[int, int], ...],
        free_cell: Optional[Tuple[int, int]],
    ) -> None:
        self._walkable = walkable
        self._shape = walkable.shape
        self._static = set(static_blocked)
        self._free_cell = free_cell
        if free_cell is not None:
            self._static.discard(free_cell)
        self.cell_item: Dict[Tuple[int, int], str] = {
            pos: color for color, pos in item_cells
        }
        self.dist: Dict[_Node, int] = {}
        self._sweep()

    def cell_free(self, x: int, y: int, remaining: FrozenSet[str]) -> bool:
        width, height = self._shape
        if not (0 <= x < width and 0 <= y < height):
            return False
        if not self._walkable[x, y]:
            return False
        cell = (x, y)
        if cell == self._free_cell:
            return True
        if cell in self._static:
            return False
        color = self.cell_item.get(cell)
        return color is None or color not in remaining

    def _sweep(self) -> None:
        width, height = self._shape
        dist = self.dist
        empty: FrozenSet[str] = frozenset()

        queue: deque = deque()
        for x in range(width):
            for y in range(height):
                if not self.cell_free(x, y, empty):
                    continue
                for direction in range(4):
                    node = (x, y, direction, empty)
                    dist[node] = 0
                    queue.append(node)

        while queue:
            node = queue.popleft()
            x, y, direction, remaining = node
            next_dist = dist[node] + 1

            # Predecessors of a turn: same cell and item set, adjacent heading.
            for pred_dir in ((direction + 1) % 4, (direction - 1) % 4):
                pred = (x, y, pred_dir, remaining)
                if pred not in dist:
                    dist[pred] = next_dist
                    queue.append(pred)

            dx, dy = DIRECTION_VECTORS[direction]

            # Predecessor of a forward move: one cell back along this heading.
            px, py = x - dx, y - dy
            pred = (px, py, direction, remaining)
            if pred not in dist and self.cell_free(px, py, remaining):
                dist[pred] = next_dist
                queue.append(pred)

            # Predecessor of a pickup: the same pose with the faced item still
            # outstanding.  The item's cell is the one in front, so the agent's
            # own cell stays passable and only the item set grows.
            color = self.cell_item.get((x + dx, y + dy))
            if color is not None and color not in remaining:
                bigger = remaining | {color}
                pred = (x, y, direction, bigger)
                if pred not in dist and self.cell_free(x, y, bigger):
                    dist[pred] = next_dist
                    queue.append(pred)

    def successor(self, node: _Node, action: int) -> Optional[_Node]:
        """State reached by ``action``, or ``None`` when it is not applicable."""
        x, y, direction, remaining = node
        if action == TURN_LEFT:
            return (x, y, (direction - 1) % 4, remaining)
        if action == TURN_RIGHT:
            return (x, y, (direction + 1) % 4, remaining)
        dx, dy = DIRECTION_VECTORS[direction]
        if action == FORWARD:
            nx, ny = x + dx, y + dy
            if not self.cell_free(nx, ny, remaining):
                return None
            return (nx, ny, direction, remaining)
        if action == PICKUP:
            color = self.cell_item.get((x + dx, y + dy))
            if color is None or color not in remaining:
                return None
            return (x, y, direction, remaining - {color})
        return None

    def first_action(self, node: _Node) -> Optional[int]:
        """A primitive action that starts a shortest plan from ``node``."""
        current = self.dist.get(node)
        if current is None or current == 0:
            return None
        for action in _ACTION_PREFERENCE:
            successor = self.successor(node, action)
            if successor is None:
                continue
            if self.dist.get(successor) == current - 1:
                return action
        return None


def _plan_for(state: dict, items: Iterable[str]) -> Tuple["_CollectionPlan", FrozenSet[str]]:
    """Return the cached distance map and the still-outstanding target set.

    Targets whose key has left the floor are already collected and drop out of
    the set; every other key on the floor is a permanent obstacle for this plan.
    """
    key_cells = live_key_cells(state)
    targets = frozenset(color for color in items if color in key_cells)
    item_cells = tuple(sorted((color, key_cells[color]) for color in targets))
    static_blocked = tuple(sorted(
        pos for color, pos in key_cells.items() if color not in targets
    ))
    agent_pos = (int(state["agent_pos"][0]), int(state["agent_pos"][1]))
    # The agent is standing there, so its own cell is passable even in the
    # degenerate case where a key shares it.  Only then does it enter the cache
    # signature, so the map stays cached across ordinary steps.
    free_cell = agent_pos if agent_pos in set(key_cells.values()) else None

    walkable = state["walkable"]
    signature: _Signature = (
        walkable.tobytes(), tuple(walkable.shape), item_cells, static_blocked, free_cell,
    )
    plan = _PLAN_CACHE.get(signature)
    if plan is None:
        plan = _CollectionPlan(walkable, item_cells, static_blocked, free_cell)
        if len(_PLAN_CACHE) >= _PLAN_CACHE_MAX:
            _PLAN_CACHE.clear()
        _PLAN_CACHE[signature] = plan
    return plan, targets


def plan_collect_all(
    state: dict, items: Iterable[str]
) -> Tuple[int, Optional[int]]:
    """Shortest primitive-action plan that collects every item of ``items``.

    Returns ``(total_actions, first_action)``.  ``total_actions`` is 0 when
    nothing is outstanding and :data:`~hrl_termination.mismatch.multi_item.UNREACHABLE`
    when no ordering of the items can be completed from the current pose;
    ``first_action`` is ``None`` in both of those cases and otherwise a MiniGrid
    primitive action (0 left, 1 right, 2 forward, 3 pickup) that starts an
    optimal plan.
    """
    plan, targets = _plan_for(state, items)
    if not targets:
        return 0, None
    node: _Node = (
        int(state["agent_pos"][0]),
        int(state["agent_pos"][1]),
        int(state["agent_dir"]),
        targets,
    )
    total = plan.dist.get(node)
    if total is None:
        return UNREACHABLE, None
    return total, plan.first_action(node)


def exact_collection_distance(state: dict, items: Iterable[str]) -> int:
    """Optimal action count to collect ``items``, or :data:`UNREACHABLE`."""
    return plan_collect_all(state, items)[0]


# ---------------------------------------------------------------------------
# Collecting a set when one item is not collectable yet
# ---------------------------------------------------------------------------


def _forward_reach(
    plan: "_CollectionPlan",
    start: _Node,
    released: str,
) -> Dict[_Node, Tuple[int, Optional[Tuple[_Node, int]]]]:
    """Cheapest way to reach every node without ever picking ``released`` up.

    A plain forward BFS over the same augmented state as the backward sweep,
    minus the one pickup that is not yet legal.  ``released`` therefore stays in
    ``remaining`` throughout, which keeps the state space at the size of a
    single unconstrained sweep — no clock has to be carried around.
    """
    reach: Dict[_Node, Tuple[int, Optional[Tuple[_Node, int]]]] = {start: (0, None)}
    queue: deque = deque([start])
    while queue:
        node = queue.popleft()
        cost = reach[node][0] + 1
        for action in (TURN_LEFT, TURN_RIGHT, FORWARD, PICKUP):
            successor = plan.successor(node, action)
            if successor is None or successor in reach:
                continue
            if released in node[3] and released not in successor[3]:
                continue  # that pickup is the one being deferred
            reach[successor] = (cost, (node, action))
            queue.append(successor)
    return reach


def plan_collect_all_with_release(
    state: dict,
    items: Iterable[str],
    released: Optional[str],
    release_step: int,
) -> Tuple[int, List[int]]:
    """Shortest plan for ``items`` when ``released`` is not collectable yet.

    ``release_step`` is the step count (from the start of the episode, which is
    where this plan is built) at which ``released`` joins the rewarded order; a
    pickup executed on that step is accepted, because the environment applies
    the order change before it credits a pickup.  Picking it up earlier would be
    rejected, so a plan that arrives early must stand still.

    The optimum decomposes cleanly.  Everything before the ``released`` pickup
    is an ordinary unconstrained plan that simply never takes that item, and
    everything after it is unconstrained too, so the only choice is the pose the
    pickup happens from.  For each such pose the cost is "get there, wait if you
    are early, take it, finish the rest", which is a forward reachability sweep
    plus the backward map that :func:`plan_collect_all` already builds.  Waiting
    is charged one action per step, exactly as the agent is charged.

    Returns ``(total_actions, actions)``; ``actions`` is the full primitive-action
    sequence, and ``total_actions`` is :data:`UNREACHABLE` with an empty sequence
    when no plan exists.
    """
    plan, targets = _plan_for(state, items)
    node: _Node = (
        int(state["agent_pos"][0]),
        int(state["agent_pos"][1]),
        int(state["agent_dir"]),
        targets,
    )
    if released is None or released not in targets or release_step <= 0:
        return _follow(plan, node)

    reach = _forward_reach(plan, node, released)
    best_cost: Optional[int] = None
    best_node: Optional[_Node] = None
    for candidate, (cost, _parent) in reach.items():
        x, y, direction, remaining = candidate
        if released not in remaining:
            continue
        dx, dy = DIRECTION_VECTORS[direction]
        if plan.cell_item.get((x + dx, y + dy)) != released:
            continue
        after = (x, y, direction, remaining - {released})
        rest = plan.dist.get(after)
        if rest is None:
            continue
        total = max(cost, release_step - 1) + 1 + rest
        if best_cost is None or total < best_cost:
            best_cost, best_node = total, candidate
    if best_node is None:
        return UNREACHABLE, []

    actions: List[int] = []
    cursor = best_node
    while reach[cursor][1] is not None:
        parent, action = reach[cursor][1]
        actions.append(action)
        cursor = parent
    actions.reverse()
    actions.extend([WAIT] * max(0, (release_step - 1) - reach[best_node][0]))
    actions.append(PICKUP)

    x, y, direction, remaining = best_node
    tail_total, tail = _follow(plan, (x, y, direction, remaining - {released}))
    if tail_total >= UNREACHABLE:
        return UNREACHABLE, []
    actions.extend(tail)
    return len(actions), actions


def _follow(plan: "_CollectionPlan", node: _Node) -> Tuple[int, List[int]]:
    """Unroll the backward map into the action sequence it prescribes."""
    total = plan.dist.get(node)
    if total is None:
        return UNREACHABLE, []
    actions: List[int] = []
    while plan.dist.get(node, 0) > 0:
        action = plan.first_action(node)
        if action is None:
            return UNREACHABLE, []
        actions.append(action)
        node = plan.successor(node, action)
    return total, actions


def clear_plan_cache() -> None:
    """Drop the memoised distance maps (used by the tests)."""
    _PLAN_CACHE.clear()
