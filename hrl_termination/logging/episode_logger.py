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
    # Ground truth the detection/decision labels are keyed on: whether the
    # option running at this step still serves the objective that actually
    # earns reward (``_true``) and the one the environment announces
    # (``_announced``).  The two differ inside a decoy window, where only the
    # announcement moved.
    after_change: bool = False
    option_invalidated_true: bool = False
    option_invalidated_announced: bool = False
    severity: Optional[str] = None
    is_decoy: bool = False
    detour: Optional[int] = None
    # M crossed the calibrated threshold on this step.
    mismatch_above_threshold: bool = False
    # The termination on this step came from beta, not from natural completion.
    strategy_termination: bool = False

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
    # Extra grid steps the new goal costs relative to the shortest path to the
    # old one; ``None`` when the generator had no geometry to measure it with.
    detour: Optional[int] = None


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
    # None when the comparison rollout was unsuccessful, unmatched, or not a
    # mathematical optimum for this intervention regime.
    regret: Optional[int] = None
    oracle_eligible: bool = False
    detection_delay: Optional[int] = None
    termination_strategy: str = ""
    mismatch_type: str = ""
    deliberation_cost_paid: float = 0.0
    # Whether the episode's change actually invalidated the option that was
    # running, judged against the objective that earns reward.  This, not the
    # generator's severity name, is what makes a firing a true or a false
    # positive.
    option_invalidated_true: bool = False
    option_invalidated_announced: bool = False
    # Detection delay restricted to crossings that happened while the option
    # really was invalidated; ``None`` when there was no such crossing.
    detection_delay_invalidated: Optional[int] = None
    # M crossed tau after t* while the option was still valid.
    detection_while_valid: bool = False
    # beta fired after t* while the option was invalidated / while it was valid.
    decision_while_invalidated: bool = False
    decision_while_valid: bool = False
    # Empirical option execution lengths (macro-durations k)
    macro_durations: List[int] = field(default_factory=list)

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

        # Track wasted primitive actions against the objective that actually
        # earns reward.  The action on the change step was selected before the
        # post-transition event and is therefore not waste; every later action
        # produced by a truly invalid option is, including the action after
        # which beta finally terminates it.
        if (
            self._track_option_waste
            and self._goal_change_step is not None
            and not record.goal_changed
            and record.option_invalidated_true
        ):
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
        oracle_eligible: bool = True,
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

        # Option-validity accounting, read back off the step records: a firing
        # while the option was invalidated is a true positive, one while it was
        # still serving the true objective is a false positive.  Whether the
        # episode itself counts as a positive is decided at the change, on the
        # option that was running then — later steps reflect the agent's own
        # reaction (chasing a decoy makes its new option invalid, which must not
        # turn a benign change into a positive).
        post_change = [rec for rec in self._step_records if rec.after_change]
        at_change = post_change[0] if post_change else None
        invalidated_steps = [
            rec for rec in post_change if rec.option_invalidated_true
        ]
        valid_steps = [
            rec for rec in post_change if not rec.option_invalidated_true
        ]
        detection_delay_invalidated = None
        crossings = [
            rec.step for rec in invalidated_steps if rec.mismatch_above_threshold
        ]
        if crossings and self._goal_change_step is not None:
            detection_delay_invalidated = min(crossings) - self._goal_change_step

        # Track empirical macro-durations k
        switch_steps = [
            (sw["step"] if isinstance(sw, dict) else sw.step)
            for sw in self._option_switches
        ]
        macro_durations: List[int] = []
        last_step = 0
        for s in sorted(switch_steps):
            if s > last_step:
                macro_durations.append(s - last_step)
                last_step = s
        if total_steps > last_step:
            macro_durations.append(total_steps - last_step)
        elif not macro_durations and total_steps > 0:
            macro_durations.append(total_steps)

        record = EpisodeRecord(
            episode_id=self._episode_id,
            total_steps=total_steps,
            success=success,
            total_reward=total_reward,
            initial_goal=self._initial_goal,
            final_goal=final_goal,
            goal_changes=self._goal_changes,
            option_switches=self._option_switches,
            macro_durations=macro_durations,
            wasted_steps=self._wasted_steps,
            oracle_steps=oracle_steps,
            oracle_steps_after_change=oracle_steps_after_change,
            regret=(total_steps - oracle_steps) if oracle_eligible else None,
            oracle_eligible=oracle_eligible,
            detection_delay=detection_delay,
            termination_strategy=self._termination_strategy,
            mismatch_type=self._mismatch_type,
            deliberation_cost_paid=deliberation_cost_paid,
            option_invalidated_true=bool(
                at_change is not None and at_change.option_invalidated_true
            ),
            option_invalidated_announced=bool(
                at_change is not None and at_change.option_invalidated_announced
            ),
            detection_delay_invalidated=detection_delay_invalidated,
            detection_while_valid=any(
                rec.mismatch_above_threshold for rec in valid_steps
            ),
            decision_while_invalidated=any(
                rec.strategy_termination for rec in invalidated_steps
            ),
            decision_while_valid=any(
                rec.strategy_termination for rec in valid_steps
            ),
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
