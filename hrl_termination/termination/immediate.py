"""
Strategy 3: Immediate Termination on Goal Change.

The option is terminated as soon as any goal change is observed, regardless
of the magnitude or direction of M. This is the maximally responsive strategy.

Expected to be highly unstable: decoy and compatible changes trigger
unnecessary replanning, incurring large deliberation costs.

Reference: hrl_report.tex Section 9.2 — Strategy 3.
"""

from __future__ import annotations

from typing import Any

from hrl_termination.options.base_option import Option
from hrl_termination.termination.base_termination import TerminationStrategy


class ImmediateTermination(TerminationStrategy):
    """
    Terminate immediately on any goal change.

    Maximally responsive but maximally unstable. Eliminates all wasted
    steps after t*, but decoy changes cause unnecessary switching.
    """

    @property
    def name(self) -> str:
        return "immediate"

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
        """
        Terminate if the goal changed or if there's any mismatch.

        Uses goal_changed flag for instantaneous detection, and also
        checks if the option's target doesn't match the current goal
        (for cases where the goal changed in a previous step and we're
        still running the wrong option).
        """
        # Check natural termination
        if active_option.termination(state) >= 1.0:
            return True

        # Terminate on any goal change
        if goal_changed:
            return True

        # Also terminate if option target doesn't match current goal
        # (catches cases where termination was delayed by one step)
        if active_option.target_goal != current_goal:
            return True

        return False
