"""
Goal-change generator for the dynamic-goal MiniGrid environment.

Implements the configurable process g_t ~ P(g_t | g_{t-1}, t) that governs
when and how the objective changes within an episode. Parameterised along
three axes: trigger timing, change severity, and frequency.

Reference: hrl_report.tex Section 8.2 — The Goal-Change Generator.
"""

from __future__ import annotations

import enum
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


UNREACHABLE = 9999

# MiniGrid heading order: 0=right, 1=down, 2=left, 3=up.
DIRECTION_VECTORS = ((1, 0), (0, 1), (-1, 0), (0, -1))


# ---------------------------------------------------------------------------
# Grid geometry helpers
# ---------------------------------------------------------------------------

_BFS_CACHE: Dict[Tuple[bytes, Tuple[int, int]], Dict[Tuple[int, int], int]] = {}
_BFS_CACHE_MAX = 512


def bfs_field(start: Tuple[int, int], walkable: np.ndarray) -> Dict[Tuple[int, int], int]:
    """Single-source BFS distances from ``start`` over the walkable grid.

    Memoised on ``(walkable, start)``: the trigger check and the severity
    selection query distances from a handful of source cells every step, and
    the wall layout is fixed for the whole episode.
    """
    start = (int(start[0]), int(start[1]))
    key = (walkable.tobytes(), start)
    cached = _BFS_CACHE.get(key)
    if cached is not None:
        return cached

    width, height = walkable.shape
    dist: Dict[Tuple[int, int], int] = {start: 0}
    queue = deque([start])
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


def grid_distance(
    start: Optional[Tuple[int, int]],
    goal: Optional[Tuple[int, int]],
    walkable: Optional[np.ndarray],
) -> int:
    """Wall-aware BFS distance in grid cells, or :data:`UNREACHABLE`."""
    if start is None or goal is None or walkable is None:
        return UNREACHABLE
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if start == goal:
        return 0
    return bfs_field(start, walkable).get(goal, UNREACHABLE)


# ---------------------------------------------------------------------------
# Action-distance BFS over (x, y, dir)
# ---------------------------------------------------------------------------
#
# ``hrl_termination.mismatch.multi_item`` holds the same geometry, but importing
# it runs ``hrl_termination.mismatch.__init__``, which pulls torch in through the
# predictive detector.  The environments must stay importable without torch, so
# the (x, y, dir) sweep lives here alongside the cell BFS.  Semantics match
# :class:`~hrl_termination.agents.shaping.ActionDistanceOracle`: keys block
# movement, the distance is measured to a state adjacent to and facing the
# target cell, and the terminal ``pickup`` counts as one action.

_ACTION_CACHE: Dict[
    Tuple[bytes, Tuple[int, int], Tuple[Tuple[int, int], ...]],
    Dict[Tuple[int, int, int], int],
] = {}
_ACTION_CACHE_MAX = 256


def action_field(
    target: Tuple[int, int],
    walkable: np.ndarray,
    blocked: Tuple[Tuple[int, int], ...] = (),
) -> Dict[Tuple[int, int, int], int]:
    """Primitive-action distances to picking up the object at ``target``."""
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

        for pred_dir in ((direction + 1) % 4, (direction - 1) % 4):
            pred = (x, y, pred_dir)
            if pred not in dist:
                dist[pred] = next_dist
                queue.append(pred)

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
    agent_pos: Optional[Tuple[int, int]],
    agent_dir: Optional[int],
    target_pos: Optional[Tuple[int, int]],
    walkable: Optional[np.ndarray],
    blocked: Tuple[Tuple[int, int], ...] = (),
) -> int:
    """Primitive actions needed to pick up the object at ``target_pos``.

    ``agent_dir=None`` returns the cheapest of the four headings.  ``blocked``
    are the cells keys occupy; the agent's own cell is always passable.
    Returns :data:`UNREACHABLE` when no route exists.
    """
    if agent_pos is None or target_pos is None or walkable is None:
        return UNREACHABLE
    agent_pos = (int(agent_pos[0]), int(agent_pos[1]))
    target_pos = (int(target_pos[0]), int(target_pos[1]))
    if agent_pos == target_pos:
        return 0
    blocked = tuple(c for c in blocked if tuple(c) != agent_pos)
    field = action_field(target_pos, walkable, blocked)
    if agent_dir is None:
        return min(
            (field.get((agent_pos[0], agent_pos[1], d), UNREACHABLE) for d in range(4)),
            default=UNREACHABLE,
        )
    return field.get((agent_pos[0], agent_pos[1], int(agent_dir)), UNREACHABLE)


# ---------------------------------------------------------------------------
# Anchored trigger timing
# ---------------------------------------------------------------------------


def _clamp_anchor_step(step: int, anchor_distance: int) -> int:
    """Keep the fire step strictly inside the anchor distance.

    ``ceil(fraction * d0)`` can land exactly on ``d0`` for a short distance and
    a high fraction (``ceil(0.75 * 3) == 3``).  The environment evaluates the
    trigger before it credits a pickup, so the change would still fire, but the
    fastest controller would meet it in the middle of collecting the item while
    a slower one would not — precisely the trajectory-dependent difference the
    anchor exists to remove.  One step below the distance keeps the item on the
    floor for every controller.
    """
    return max(1, min(step, anchor_distance - 1)) if anchor_distance > 1 else 1


def anchored_step(
    anchor_distance: Optional[int],
    fraction: float,
) -> Optional[int]:
    """Step at which an anchored change fires, given the anchor distance.

    ``anchor_distance`` is the primitive-action distance from the agent's reset
    pose to the item the intervention will remove.  No controller can have
    collected that item before ``anchor_distance`` actions have been spent, so
    firing at a fraction of it lands the same intervention on the same step for
    every controller evaluated on the seed.  Returns ``None`` when the distance
    is missing or unreachable, which is the caller's cue to fall back.
    """
    if anchor_distance is None or anchor_distance >= UNREACHABLE or anchor_distance <= 0:
        return None
    step = max(1, int(math.ceil(float(fraction) * anchor_distance)))
    return _clamp_anchor_step(step, anchor_distance)


def anchored_random_step(
    anchor_distance: Optional[int],
    window: Tuple[float, float],
    rng: np.random.Generator,
) -> Optional[int]:
    """Seed-determined anchored step drawn from ``window`` * the anchor distance."""
    if anchor_distance is None or anchor_distance >= UNREACHABLE or anchor_distance <= 0:
        return None
    low_fraction, high_fraction = float(window[0]), float(window[1])
    low = _clamp_anchor_step(
        max(1, int(math.ceil(low_fraction * anchor_distance))), anchor_distance
    )
    high = _clamp_anchor_step(
        max(low, int(math.ceil(high_fraction * anchor_distance))), anchor_distance
    )
    return int(rng.integers(low, max(low, high) + 1))


def path_detour(
    agent_pos: Tuple[int, int],
    candidate_pos: Tuple[int, int],
    target_pos: Tuple[int, int],
    walkable: np.ndarray,
) -> int:
    """Extra grid steps needed to visit ``candidate_pos`` on the way to ``target_pos``.

    ``0`` means the candidate lies on a shortest path from the agent to the
    current target, i.e. pursuing it costs the agent nothing.
    """
    to_candidate = grid_distance(agent_pos, candidate_pos, walkable)
    candidate_to_target = grid_distance(candidate_pos, target_pos, walkable)
    direct = grid_distance(agent_pos, target_pos, walkable)
    if (
        to_candidate >= UNREACHABLE
        or candidate_to_target >= UNREACHABLE
        or direct >= UNREACHABLE
    ):
        return UNREACHABLE
    return to_candidate + candidate_to_target - direct


def select_by_detour(
    candidates: Dict[str, Tuple[int, int]],
    agent_pos: Tuple[int, int],
    target_pos: Optional[Tuple[int, int]],
    walkable: Optional[np.ndarray],
    severity: "ChangeSeverity",
    compatible_max_detour: int,
    conflicting_min_detour: int,
    rng: np.random.Generator,
) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """Pick the replacement colour whose detour matches the requested severity.

    Returns ``(colour, detour, skip_reason)``. ``colour`` is ``None`` when no
    candidate satisfies the severity's detour tolerance, in which case
    ``skip_reason`` names the failure so callers can report how often a
    severity had no valid instantiation.

    * ``COMPATIBLE`` takes the smallest detour, and only if it is within
      ``compatible_max_detour`` — the new objective must be reachable almost
      for free from the option already running.
    * ``CONFLICTING`` takes the largest detour, and only if it is at least
      ``conflicting_min_detour`` — the new objective must genuinely invalidate
      the running option.
    * ``DECOY`` is any other colour.  A decoy only changes what is announced
      to the agent, never what the environment rewards, so its geometry is
      recorded but not constrained.
    """
    if not candidates:
        return None, None, "no_candidate_colour"

    names = sorted(candidates)

    if severity == ChangeSeverity.DECOY:
        colour = str(rng.choice(names))
        detour = (
            path_detour(agent_pos, candidates[colour], target_pos, walkable)
            if walkable is not None and target_pos is not None
            else None
        )
        return colour, detour, None

    if walkable is None or target_pos is None:
        # No geometry available: fall back to an unconstrained random choice.
        return str(rng.choice(names)), None, None

    detours = {
        colour: path_detour(agent_pos, pos, target_pos, walkable)
        for colour, pos in candidates.items()
    }
    reachable = {c: d for c, d in detours.items() if d < UNREACHABLE}
    if not reachable:
        return None, None, "no_reachable_candidate"

    if severity == ChangeSeverity.COMPATIBLE:
        colour = min(sorted(reachable), key=lambda c: reachable[c])
        detour = reachable[colour]
        if detour > compatible_max_detour:
            return None, detour, "no_compatible_candidate"
        return colour, detour, None

    if severity == ChangeSeverity.CONFLICTING:
        colour = max(sorted(reachable), key=lambda c: reachable[c])
        detour = reachable[colour]
        if detour < conflicting_min_detour:
            return None, detour, "no_conflicting_candidate"
        return colour, detour, None

    colour = str(rng.choice(names))
    return colour, detours.get(colour), None


# ---------------------------------------------------------------------------
# Enums for configuration
# ---------------------------------------------------------------------------

class TriggerMode(enum.Enum):
    """When the goal change fires.

    ``ANCHORED`` / ``ANCHORED_RANDOM`` schedule the step at reset as a fraction
    of the primitive-action distance from the agent's reset pose to the original
    goal key.  The fastest possible controller still needs that whole distance to
    reach the key, so a fraction below one fires before any controller can have
    finished — the change lands in essentially every episode, on the same step,
    for every controller evaluated on the seed.  Fixed steps cannot do that (a
    fast controller finishes first), and progress-conditioned steps are
    trajectory-dependent by construction.
    """
    FIXED_STEP = "fixed_step"
    UNIFORM_RANDOM = "uniform_random"
    PROGRESS_CONDITIONED = "progress_conditioned"
    ANCHORED = "anchored"
    ANCHORED_RANDOM = "anchored_random"


ANCHORED_MODES = (TriggerMode.ANCHORED, TriggerMode.ANCHORED_RANDOM)


class ChangeSeverity(enum.Enum):
    """How the new goal relates to the current option."""
    CONFLICTING = "conflicting"
    COMPATIBLE = "compatible"
    DECOY = "decoy"


class ChangeFrequency(enum.Enum):
    """How many goal switches per episode."""
    SINGLE = "single"
    MULTI = "multi"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class GoalChangeEvent:
    """Record of a single goal-change that occurred during an episode."""
    step: int
    old_goal: str
    new_goal: str
    severity: ChangeSeverity
    is_decoy: bool = False
    decoy_revert_step: Optional[int] = None
    # Extra grid steps the new goal costs relative to the shortest path to the
    # old one (see :func:`path_detour`); ``None`` when geometry was unavailable.
    detour: Optional[int] = None
    # True when the event only changes what is *announced* to the agent and
    # leaves the rewarded objective alone.  Decoys — both the announcement and
    # its revert — are announced-only; conflicting and compatible changes move
    # the rewarded objective too.
    announced_only: bool = False


# ---------------------------------------------------------------------------
# Goal-change generator
# ---------------------------------------------------------------------------

class GoalChangeGenerator:
    """
    Configurable goal-change process for the dynamic-goal environment.

    Parameters
    ----------
    available_goals : list of str
        All possible goal colours (e.g., ["red", "blue", "green", "yellow"]).
    mode : TriggerMode
        When goal changes fire.
    severity : ChangeSeverity
        How the new goal relates to the current option.
    frequency : ChangeFrequency
        How many goal changes are allowed per episode.
    fixed_change_step : int
        Step at which the goal changes (for FIXED_STEP mode).
    random_window : tuple of (int, int)
        (t_min, t_max) — uniform-random window (for UNIFORM_RANDOM mode).
    progress_threshold : float
        Fraction of the BFS distance to the original goal the agent must cover
        before the change fires (for PROGRESS_CONDITIONED mode, in [0, 1]).
    anchor_fraction : float
        Fraction of the reset action distance to the original goal at which an
        ANCHORED change fires.
    anchor_window : tuple of (float, float)
        Fraction window an ANCHORED_RANDOM change is drawn from.
    compatible_max_detour : int
        Largest detour (extra grid steps, see :func:`path_detour`) a candidate
        may cost and still count as a COMPATIBLE change.
    conflicting_min_detour : int
        Smallest detour a candidate must cost to count as a CONFLICTING change.
    max_switches : int
        Maximum number of goal switches per episode (for MULTI frequency).
    decoy_duration : int
        Number of steps a decoy goal persists before reverting.
    rng : np.random.Generator or None
        Random number generator for reproducibility.
    key_positions : dict mapping colour → (x, y) or None
        Needed for severity-aware goal selection and progress conditioning.
    selection_reference : str
        ``"current_agent"`` selects compatible/conflicting goals relative to
        the agent when the change fires. ``"initial_agent"`` uses its reset
        position instead, making goal schedules identical for agents evaluated
        on the same seeded episode.
    """

    def __init__(
        self,
        available_goals: List[str],
        mode: TriggerMode = TriggerMode.FIXED_STEP,
        severity: ChangeSeverity = ChangeSeverity.CONFLICTING,
        frequency: ChangeFrequency = ChangeFrequency.SINGLE,
        fixed_change_step: int = 25,
        random_window: Tuple[int, int] = (10, 50),
        progress_threshold: float = 0.5,
        anchor_fraction: float = 0.5,
        anchor_window: Tuple[float, float] = (0.25, 0.75),
        compatible_max_detour: int = 2,
        conflicting_min_detour: int = 4,
        max_switches: int = 1,
        decoy_duration: int = 5,
        rng: Optional[np.random.Generator] = None,
        key_positions: Optional[dict] = None,
        selection_reference: str = "initial_agent",
    ):
        self.available_goals = list(available_goals)
        self.mode = mode
        self.severity = severity
        self.frequency = frequency
        self.fixed_change_step = fixed_change_step
        self.random_window = random_window
        self.progress_threshold = progress_threshold
        self.anchor_fraction = anchor_fraction
        self.anchor_window = tuple(anchor_window)
        self.compatible_max_detour = compatible_max_detour
        self.conflicting_min_detour = conflicting_min_detour
        self.max_switches = max_switches if frequency == ChangeFrequency.MULTI else 1
        self.decoy_duration = decoy_duration
        self.rng = rng or np.random.default_rng()
        self.key_positions = key_positions or {}
        if selection_reference not in {"current_agent", "initial_agent"}:
            raise ValueError("selection_reference must be 'current_agent' or 'initial_agent'")
        self.selection_reference = selection_reference

        # Episode state (reset each episode)
        self._switches_made: int = 0
        self._scheduled_step: Optional[int] = None
        self._current_goal: Optional[str] = None
        self._original_goal: Optional[str] = None
        self._decoy_active: bool = False
        self._decoy_revert_step: Optional[int] = None
        self._decoy_original_goal: Optional[str] = None
        self._events: List[GoalChangeEvent] = []
        self._initial_agent_pos: Optional[Tuple[int, int]] = None
        self._initial_agent_dir: Optional[int] = None
        self._walkable: Optional[np.ndarray] = None
        self._progress_baseline: Optional[int] = None

        # Anchored triggering state, exposed for diagnostics.
        self.anchor_distance: Optional[int] = None
        self.anchor_fraction_used: Optional[float] = None
        self.anchor_fallback: bool = False
        # The whole intervention, decided at reset under anchored timing with
        # ``selection_reference="initial_agent"`` so the schedule an oracle can
        # be told about is the schedule every controller actually gets.
        self.planned_new_goal: Optional[str] = None
        self.planned_detour: Optional[int] = None
        self._planned_skip_reason: Optional[str] = None

        # Diagnostics: why the most recent trigger produced no change, and how
        # often that happened this episode.
        self.last_skip_reason: Optional[str] = None
        self.skipped_change_count: int = 0
        self.last_detour: Optional[int] = None

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def reset(
        self,
        initial_goal: str,
        max_steps: int,
        initial_agent_pos: Optional[Tuple[int, int]] = None,
        walkable: Optional[np.ndarray] = None,
        initial_agent_dir: Optional[int] = None,
    ) -> None:
        """Call at the start of each episode.

        ``walkable`` is the episode's boolean wall map (``True`` = passable).
        It is required for PROGRESS_CONDITIONED triggering and for the
        detour-based COMPATIBLE / CONFLICTING selection; walls are static for
        the episode, so one snapshot taken at reset is enough.
        ``initial_agent_dir`` is the reset heading, which the anchored modes
        need because they measure the distance to the goal in primitive actions
        rather than in cells.
        """
        self._switches_made = 0
        self._current_goal = initial_goal
        self._original_goal = initial_goal
        self._decoy_active = False
        self._decoy_revert_step = None
        self._decoy_original_goal = None
        self._events = []
        self._initial_agent_pos = initial_agent_pos
        self._initial_agent_dir = initial_agent_dir
        self._walkable = walkable
        self._progress_baseline = None
        self.anchor_distance = None
        self.anchor_fraction_used = None
        self.anchor_fallback = False
        self.planned_new_goal = None
        self.planned_detour = None
        self._planned_skip_reason = None
        self.last_skip_reason = None
        self.skipped_change_count = 0
        self.last_detour = None

        # Pre-schedule the change step based on trigger mode
        if self.mode == TriggerMode.FIXED_STEP:
            self._scheduled_step = self.fixed_change_step
        elif self.mode == TriggerMode.UNIFORM_RANDOM:
            low, high = self.random_window
            high = min(high, max_steps - 1)
            if low < high:
                self._scheduled_step = int(self.rng.integers(low, high))
            else:
                self._scheduled_step = low
        elif self.mode == TriggerMode.PROGRESS_CONDITIONED:
            # The step is determined by the agent's own progress; the baseline
            # is the BFS distance from the reset position to the original goal.
            self._scheduled_step = None
            goal_pos = self.key_positions.get(self._original_goal)
            if walkable is None or initial_agent_pos is None or goal_pos is None:
                raise ValueError(
                    "PROGRESS_CONDITIONED triggering needs the agent's reset "
                    "position, the key positions and the walkable grid; pass "
                    "initial_agent_pos and walkable to reset()."
                )
            self._progress_baseline = grid_distance(
                initial_agent_pos, goal_pos, walkable
            )
        elif self.mode in ANCHORED_MODES:
            self._schedule_anchored(initial_goal)

    def _schedule_anchored(self, initial_goal: str) -> None:
        """Fix the anchored fire step, and the intervention, at reset.

        The anchor is the primitive-action distance from the reset pose to the
        original goal key; the change fires at a fraction of it, so it always
        lands before any controller can have picked that key up.  Under
        ``selection_reference="initial_agent"`` the replacement is chosen here
        too, so the whole schedule is known at reset and an oracle can be told
        about it.  A goal that has no measurable distance falls back to
        ``fixed_change_step`` and is flagged with ``anchor_fallback``.
        """
        goal_pos = self.key_positions.get(initial_goal)
        blocked = tuple(
            (int(p[0]), int(p[1])) for p in self.key_positions.values()
        )
        distance = action_distance(
            self._initial_agent_pos,
            self._initial_agent_dir,
            goal_pos,
            self._walkable,
            blocked,
        )
        self.anchor_distance = None if distance >= UNREACHABLE else int(distance)

        if self.mode == TriggerMode.ANCHORED:
            self.anchor_fraction_used = float(self.anchor_fraction)
            scheduled = anchored_step(self.anchor_distance, self.anchor_fraction)
        else:
            scheduled = anchored_random_step(
                self.anchor_distance, self.anchor_window, self.rng
            )
            self.anchor_fraction_used = (
                None if self.anchor_distance in (None, 0)
                else scheduled / self.anchor_distance
            )

        if scheduled is None:
            self.anchor_fallback = True
            self.anchor_fraction_used = None
            self._scheduled_step = self.fixed_change_step
        else:
            self._scheduled_step = scheduled

        if self.selection_reference == "initial_agent":
            new_goal, detour, skip_reason = self._select_new_goal(
                initial_goal, self._initial_agent_pos or (0, 0)
            )
            self.planned_new_goal = new_goal
            self.planned_detour = detour
            self._planned_skip_reason = skip_reason

    def step(
        self,
        current_step: int,
        agent_pos: Tuple[int, int],
        current_goal: str,
    ) -> Optional[GoalChangeEvent]:
        """
        Check whether the goal changes at this step.

        Parameters
        ----------
        current_step : int
            The current environment step (0-indexed).
        agent_pos : (x, y)
            Agent's current grid position.
        current_goal : str
            The currently active goal colour.

        Returns
        -------
        GoalChangeEvent or None
            A change event if the goal changed, else None.
        """
        # Handle decoy revert
        if self._decoy_active and current_step >= self._decoy_revert_step:
            event = GoalChangeEvent(
                step=current_step,
                old_goal=current_goal,
                new_goal=self._decoy_original_goal,
                severity=ChangeSeverity.DECOY,
                is_decoy=True,
                decoy_revert_step=current_step,
                announced_only=True,
            )
            self._current_goal = self._decoy_original_goal
            self._decoy_active = False
            self._events.append(event)
            return event

        # Check if we've exhausted allowed switches
        if self._switches_made >= self.max_switches:
            return None

        # Check trigger condition
        should_fire = self._check_trigger(current_step, agent_pos)
        if not should_fire:
            return None

        # Select the new goal based on severity.  Anchored timing decided the
        # whole intervention at reset, so the plan is applied verbatim.
        if self.mode in ANCHORED_MODES and self.selection_reference == "initial_agent":
            new_goal = self.planned_new_goal
            detour = self.planned_detour
            skip_reason = self._planned_skip_reason
        else:
            selection_pos = agent_pos
            if (
                self.selection_reference == "initial_agent"
                and self._initial_agent_pos is not None
            ):
                selection_pos = self._initial_agent_pos
            new_goal, detour, skip_reason = self._select_new_goal(
                current_goal, selection_pos
            )
        if new_goal is None:
            # The trigger fired but no colour satisfied the severity's detour
            # tolerance, so no change happens. Record why: experiments need to
            # report how many episodes had no valid change of this severity.
            self.last_skip_reason = skip_reason
            self.last_detour = detour
            self.skipped_change_count += 1
            return None
        self.last_skip_reason = None
        self.last_detour = detour

        # Handle decoy: store original and schedule revert
        is_decoy = self.severity == ChangeSeverity.DECOY
        if is_decoy:
            self._decoy_active = True
            self._decoy_original_goal = current_goal
            self._decoy_revert_step = current_step + self.decoy_duration

        event = GoalChangeEvent(
            step=current_step,
            old_goal=current_goal,
            new_goal=new_goal,
            severity=self.severity,
            is_decoy=is_decoy,
            decoy_revert_step=self._decoy_revert_step if is_decoy else None,
            detour=detour,
            announced_only=is_decoy,
        )

        self._current_goal = new_goal
        self._switches_made += 1
        self._events.append(event)
        return event

    @property
    def events(self) -> List[GoalChangeEvent]:
        """All goal-change events that have occurred this episode."""
        return list(self._events)

    @property
    def scheduled_step(self) -> Optional[int]:
        """Step the change is scheduled for, or ``None`` under progress timing."""
        return self._scheduled_step

    def schedule_info(self) -> dict:
        """What is known about this episode's change before it fires."""
        return {
            "trigger_mode": self.mode.value,
            "scheduled_change_step": self._scheduled_step,
            "anchor_distance": self.anchor_distance,
            "anchor_fraction_used": self.anchor_fraction_used,
            "anchor_fallback": self.anchor_fallback,
            "planned_new_goal": self.planned_new_goal,
            "planned_detour": self.planned_detour,
            "planned_skip_reason": self._planned_skip_reason,
            "selection_reference": self.selection_reference,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_trigger(self, current_step: int, agent_pos: Tuple[int, int]) -> bool:
        """Determine whether the goal change should fire at this step."""
        if self.mode == TriggerMode.FIXED_STEP:
            return current_step == self._scheduled_step

        elif self.mode == TriggerMode.UNIFORM_RANDOM:
            return current_step == self._scheduled_step

        elif self.mode in ANCHORED_MODES:
            return current_step == self._scheduled_step

        elif self.mode == TriggerMode.PROGRESS_CONDITIONED:
            # Fire once the agent has closed >= threshold of the BFS distance
            # from its reset position to the original goal key.
            baseline = self._progress_baseline
            if baseline is None:
                return False
            if baseline <= 0 or baseline >= UNREACHABLE:
                # Nothing to make progress on: fire immediately.
                return True
            goal_pos = self.key_positions.get(self._original_goal)
            remaining = grid_distance(agent_pos, goal_pos, self._walkable)
            if remaining >= UNREACHABLE:
                return False
            progress = 1.0 - (remaining / baseline)
            return progress >= self.progress_threshold

        return False

    def _select_new_goal(
        self, current_goal: str, agent_pos: Tuple[int, int]
    ) -> Tuple[Optional[str], Optional[int], Optional[str]]:
        """Select a new goal colour based on the configured severity.

        Severity is defined by the *detour* a candidate imposes on the agent's
        shortest path to the current goal: COMPATIBLE changes stay on that
        path (within ``compatible_max_detour``), CONFLICTING changes pull the
        agent as far off it as possible (at least ``conflicting_min_detour``),
        and DECOY is any other colour because it reverts.

        Returns ``(colour, detour, skip_reason)``; ``colour`` is ``None`` when
        no candidate qualifies.
        """
        candidates = {
            g: pos
            for g, pos in self.key_positions.items()
            if g != current_goal and g in self.available_goals
        }
        if not candidates:
            others = [g for g in self.available_goals if g != current_goal]
            if not others:
                return None, None, "no_candidate_colour"
            return str(self.rng.choice(others)), None, None

        return select_by_detour(
            candidates=candidates,
            agent_pos=agent_pos,
            target_pos=self.key_positions.get(current_goal),
            walkable=self._walkable,
            severity=self.severity,
            compatible_max_detour=self.compatible_max_detour,
            conflicting_min_detour=self.conflicting_min_detour,
            rng=self.rng,
        )
