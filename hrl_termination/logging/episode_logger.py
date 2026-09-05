"""
Episode logging: per-step and per-episode recording.

Records all data needed for computing the proposal's evaluation metrics:
detection delay, wasted steps, switching frequency, regret, etc.

Reference: hrl_report.tex Section 9 — Student Split and Metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class StepRecord:
    """Record of a single environment step."""
    step: int
    agent_pos: Tuple[int, int]
    agent_dir: int
    active_option: str
    current_goal: str
    goal_changed: bool
    change_type: Optional[str] = None       # "conflicting" / "compatible" / "decoy"
    mismatch_score: float = 0.0
    termination_triggered: bool = False
    action_taken: int = 0
    reward: float = 0.0
    done: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GoalChangeRecord:
    """Record of a goal-change event."""
    step: int
    old_goal: str
    new_goal: str
    severity: str
    is_decoy: bool = False


@dataclass
class OptionSwitchRecord:
    """Record of an option switch event."""
    step: int
    old_option: str
    new_option: str
    reason: str  # "termination_strategy" | "natural" | "goal_change"


@dataclass
class EpisodeRecord:
    """Summary record for a complete episode."""
    episode_id: int
    total_steps: int
    success: bool
    total_reward: float
    initial_goal: str
    final_goal: str
    goal_changes: List[GoalChangeRecord] = field(default_factory=list)
    option_switches: List[OptionSwitchRecord] = field(default_factory=list)
    wasted_steps: int = 0
    oracle_steps: int = 0
    # Primitive actions the oracle still needed after the goal change; the
    # denominator for ``wasted_steps_ratio`` (proposal §9.1: wasted steps are
    # "measured against the BFS-optimal step count for comparison").
    oracle_steps_after_change: int = 0
    # Signed: ``total_steps - oracle_steps``.  Clamping this at zero would hide
    # episodes the agent finished faster than the oracle, which is exactly the
    # evidence that the oracle is not optimal.
    regret: int = 0
    detection_delay: Optional[int] = None
    termination_strategy: str = ""
    mismatch_type: str = ""
    deliberation_cost_paid: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class EpisodeLogger:
    """
    Logger that records per-step data and produces episode summaries.

    Usage:
        logger = EpisodeLogger(output_dir="results/exp1")
        logger.start_episode(episode_id=0, initial_goal="red", ...)
        # ... during episode ...
        logger.log_step(StepRecord(...))
        logger.log_goal_change(GoalChangeRecord(...))
        logger.log_option_switch(OptionSwitchRecord(...))
        # ... at end ...
        record = logger.end_episode(success=True, total_reward=1.0, ...)
    """

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        # Current episode state
        self._episode_id: int = 0
        self._initial_goal: str = ""
        self._current_goal: str = ""
        self._step_records: List[StepRecord] = []
        self._goal_changes: List[GoalChangeRecord] = []
        self._option_switches: List[OptionSwitchRecord] = []
        self._first_mismatch_step: Optional[int] = None
        self._first_mismatch_after_change: Optional[int] = None
        self._goal_change_step: Optional[int] = None
        self._wasted_steps: int = 0
        self._termination_strategy: str = ""
        self._mismatch_type: str = ""
        self._track_option_waste: bool = True

        # Accumulated episode records
        self._all_episodes: List[EpisodeRecord] = []

    def start_episode(
        self,
        episode_id: int,
        initial_goal: str,
        termination_strategy: str = "",
        mismatch_type: str = "",
        track_option_waste: bool = True,
    ) -> None:
        """Begin recording a new episode."""
        self._episode_id = episode_id
        self._initial_goal = initial_goal
        self._current_goal = initial_goal
        self._step_records = []
        self._goal_changes = []
        self._option_switches = []
        self._first_mismatch_step = None
        self._first_mismatch_after_change = None
        self._goal_change_step = None
        self._wasted_steps = 0
        self._termination_strategy = termination_strategy
        self._mismatch_type = mismatch_type
        self._track_option_waste = track_option_waste

    def log_step(self, record: StepRecord) -> None:
        """Record a single step."""
        self._step_records.append(record)

        # Track wasted steps: steps under obsolete option after goal change
        if (
            self._track_option_waste
            and self._goal_change_step is not None
            and not record.termination_triggered
        ):
            # Both scripted ``NavigateTo(goal)`` and learned
            # ``RLNavigateTo(goal)`` options are aligned when their target
            # suffix matches the current goal.
            if not record.active_option.endswith(f"({record.current_goal})"):
                # Still running the wrong option
                self._wasted_steps += 1

    def log_goal_change(self, record: GoalChangeRecord) -> None:
        """Record a goal-change event."""
        self._goal_changes.append(record)
        self._current_goal = record.new_goal
        if self._goal_change_step is None:
            self._goal_change_step = record.step

    def log_option_switch(self, record: OptionSwitchRecord) -> None:
        """Record an option switch event."""
        self._option_switches.append(record)

    def log_mismatch_detection(self, step: int) -> None:
        """Record when mismatch was first detected above threshold.

        Two crossings are tracked: the first ever (kept for back-compat) and
        the first at or after the goal change, which is the one the proposal's
        detection delay is defined against ("steps between the true goal change
        at t* and the first step at which M crosses a calibrated threshold").
        """
        if self._first_mismatch_step is None:
            self._first_mismatch_step = step
        if (
            self._goal_change_step is not None
            and self._first_mismatch_after_change is None
            and step >= self._goal_change_step
        ):
            self._first_mismatch_after_change = step

    def end_episode(
        self,
        success: bool,
        total_reward: float,
        oracle_steps: int = 0,
        deliberation_cost_paid: float = 0.0,
        oracle_steps_after_change: int = 0,
    ) -> EpisodeRecord:
        """
        Finalize and return the episode record.

        Also writes step-level data to disk if output_dir is set.
        """
        total_steps = len(self._step_records)
        final_goal = self._current_goal

        # Compute detection delay: steps from t* to the first threshold crossing
        # at or after t*.  Crossings that predate the change are not detections
        # of it and are excluded.
        detection_delay = None
        if (
            self._goal_change_step is not None
            and self._first_mismatch_after_change is not None
        ):
            detection_delay = self._first_mismatch_after_change - self._goal_change_step

        record = EpisodeRecord(
            episode_id=self._episode_id,
            total_steps=total_steps,
            success=success,
            total_reward=total_reward,
            initial_goal=self._initial_goal,
            final_goal=final_goal,
            goal_changes=self._goal_changes,
            option_switches=self._option_switches,
            wasted_steps=self._wasted_steps,
            oracle_steps=oracle_steps,
            oracle_steps_after_change=oracle_steps_after_change,
            regret=total_steps - oracle_steps,
            detection_delay=detection_delay,
            termination_strategy=self._termination_strategy,
            mismatch_type=self._mismatch_type,
            deliberation_cost_paid=deliberation_cost_paid,
        )

        self._all_episodes.append(record)

        # Write to disk
        if self.output_dir:
            self._write_episode(record)

        return record

    @property
    def all_episodes(self) -> List[EpisodeRecord]:
        """All recorded episode summaries."""
        return list(self._all_episodes)

    def _write_episode(self, record: EpisodeRecord) -> None:
        """Write episode summary to JSONL file."""
        summary_file = self.output_dir / "episodes.jsonl"
        with open(summary_file, "a") as f:
            f.write(json.dumps(record.to_dict(), default=str) + "\n")

        # Optionally write step-level data
        steps_file = self.output_dir / f"steps_ep{record.episode_id}.jsonl"
        with open(steps_file, "w") as f:
            for step_rec in self._step_records:
                f.write(json.dumps(step_rec.to_dict(), default=str) + "\n")
