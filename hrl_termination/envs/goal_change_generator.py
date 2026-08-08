"""
Goal-change generator for the dynamic-goal MiniGrid environment.

Implements the configurable process g_t ~ P(g_t | g_{t-1}, t) that governs
when and how the objective changes within an episode. Parameterised along
three axes: trigger timing, change severity, and frequency.

Reference: hrl_report.tex Section 8.2 — The Goal-Change Generator.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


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
        Fraction of distance to original goal the agent must cover before
        the change fires (for PROGRESS_CONDITIONED mode, in [0, 1]).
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

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def reset(
        self,
        initial_goal: str,
        max_steps: int,
        initial_agent_pos: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Call at the start of each episode."""
        self._switches_made = 0
        self._current_goal = initial_goal
        self._original_goal = initial_goal
        self._decoy_active = False
        self._decoy_revert_step = None
        self._decoy_original_goal = None
        self._events = []
        self._initial_agent_pos = initial_agent_pos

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
            # Step is determined dynamically; no pre-scheduling
            self._scheduled_step = None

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
        new_goal = self._select_new_goal(current_goal, selection_pos)
        if new_goal is None:
            return None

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
            # Fire when agent has covered >= threshold fraction of the distance
            if self._original_goal not in self.key_positions:
                # Fallback: can't condition on progress without positions
                return False
            goal_pos = self.key_positions[self._original_goal]
            # Use initial distance (computed from agent start) vs current distance
            initial_dist = self._manhattan(agent_pos, goal_pos)
            # We need the agent's starting position, but we approximate by
            # checking if the agent is "close enough" to the goal.
            # Actually, we track progress as: fraction = 1 - (current_dist / initial_dist)
            # But we don't store initial_dist. Let's use a simpler heuristic:
            # Fire when agent is within (1 - threshold) * grid_diagonal of the goal.
            # For a more accurate implementation, we'd store the initial distance
            # at reset time. For now, fire on first call after progress check.
            if not hasattr(self, "_initial_dist"):
                self._initial_dist = initial_dist
                return False
            if self._initial_dist == 0:
                return True
            progress = 1.0 - (initial_dist / self._initial_dist)
            return progress >= self.progress_threshold

        return False

    def _select_new_goal(
        self, current_goal: str, agent_pos: Tuple[int, int]
    ) -> Optional[str]:
        """
        Select a new goal colour based on the configured severity.

        For CONFLICTING: pick the goal farthest from the agent.
        For COMPATIBLE: pick the goal closest to the agent (on the path).
        For DECOY: pick any different goal (it will revert).
        """
        candidates = [g for g in self.available_goals if g != current_goal]
        if not candidates:
            return None

        if not self.key_positions:
            # No position info: pick randomly
            return self.rng.choice(candidates)

        if self.severity == ChangeSeverity.CONFLICTING:
            # Pick the goal whose key is farthest from the agent
            return max(
                candidates,
                key=lambda g: self._manhattan(
                    agent_pos, self.key_positions.get(g, agent_pos)
                ),
            )

        elif self.severity == ChangeSeverity.COMPATIBLE:
            # Pick the goal whose key is closest to the agent (on the path)
            return min(
                candidates,
                key=lambda g: self._manhattan(
                    agent_pos, self.key_positions.get(g, agent_pos)
                ),
            )

        elif self.severity == ChangeSeverity.DECOY:
            # Pick any different goal — it will revert
            return self.rng.choice(candidates)

        # Fallback
        return self.rng.choice(candidates)

    @staticmethod
    def _manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
        """Manhattan distance between two grid positions."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
