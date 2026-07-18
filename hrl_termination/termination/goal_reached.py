"""
Strategy 2: Goal-Reached Termination.

The option terminates if and only if its original sub-goal has been achieved,
irrespective of whether the overarching objective g has changed. This captures
the "finish what you started" philosophy.

Reference: hrl_report.tex Section 9.2 — Strategy 2.
"""

from __future__ import annotations

from typing import Any

from hrl_termination.options.base_option import Option
from hrl_termination.termination.base_termination import TerminationStrategy


class GoalReachedTermination(TerminationStrategy):
    """
    Terminate only when the option's original sub-goal is achieved.

    The option completes its intended navigation regardless of goal changes.
    More responsive than fixed-duration for fast options, but still oblivious
    to objective changes.
    """

    @property
    def name(self) -> str:
        return "goal_reached"

    def should_terminate(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
        mismatch_signal: float,
        step_count: int,
        goal_changed: bool = False,
        **kwargs: Any,
    ) -> bool:
        """Terminate only when the option naturally terminates (sub-goal reached)."""
        return active_option.termination(state) >= 1.0
