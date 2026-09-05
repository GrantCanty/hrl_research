"""
Goal-change generator for the dynamic-goal MiniGrid environment.

Implements the configurable process g_t ~ P(g_t | g_{t-1}, t) that governs
when and how the objective changes within an episode. Parameterised along
three axes: trigger timing, change severity, and frequency.

Reference: hrl_report.tex Section 8.2 — The Goal-Change Generator.
"""

from __future__ import annotations

import enum
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


UNREACHABLE = 9999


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
    """When the goal change fires."""
    FIXED_STEP = "fixed_step"
    UNIFORM_RANDOM = "uniform_random"
    PROGRESS_CONDITIONED = "progress_conditioned"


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
        compatible_max_detour: int = 2,
        conflicting_min_detour: int = 4,
        max_switches: int = 1,
        decoy_duration: int = 5,
        rng: Optional[np.random.Generator] = None,
        key_positions: Optional[dict] = None,
        selection_reference: str = "current_agent",
    ):
        self.available_goals = list(available_goals)
        self.mode = mode
        self.severity = severity
        self.frequency = frequency
        self.fixed_change_step = fixed_change_step
        self.random_window = random_window
        self.progress_threshold = progress_threshold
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
        self._walkable: Optional[np.ndarray] = None
        self._progress_baseline: Optional[int] = None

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
    ) -> None:
        """Call at the start of each episode.

        ``walkable`` is the episode's boolean wall map (``True`` = passable).
        It is required for PROGRESS_CONDITIONED triggering and for the
        detour-based COMPATIBLE / CONFLICTING selection; walls are static for
        the episode, so one snapshot taken at reset is enough.
        """
        self._switches_made = 0
        self._current_goal = initial_goal
        self._original_goal = initial_goal
        self._decoy_active = False
        self._decoy_revert_step = None
        self._decoy_original_goal = None
        self._events = []
        self._initial_agent_pos = initial_agent_pos
        self._walkable = walkable
        self._progress_baseline = None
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

        # Select the new goal based on severity
        selection_pos = agent_pos
        if self.selection_reference == "initial_agent" and self._initial_agent_pos is not None:
            selection_pos = self._initial_agent_pos
        new_goal, detour, skip_reason = self._select_new_goal(current_goal, selection_pos)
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

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_trigger(self, current_step: int, agent_pos: Tuple[int, int]) -> bool:
        """Determine whether the goal change should fire at this step."""
        if self.mode == TriggerMode.FIXED_STEP:
            return current_step == self._scheduled_step

        elif self.mode == TriggerMode.UNIFORM_RANDOM:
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
