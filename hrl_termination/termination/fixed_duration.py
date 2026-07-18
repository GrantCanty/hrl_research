"""
Strategy 1: Fixed-Duration Termination.

The option executes for a pre-specified number of steps T_fixed (or until
its native termination β_o(s) fires), completely ignoring any change in g.

This is the unresponsive baseline: maximum regret when objectives change,
but zero false-positive-induced switching.

Reference: hrl_report.tex Section 9.2 — Strategy 1.
"""

from __future__ import annotations

from typing import Any

from hrl_termination.options.base_option import Option
from hrl_termination.termination.base_termination import TerminationStrategy


class FixedDurationTermination(TerminationStrategy):
    """
    Terminate only after T_fixed steps or when the option naturally terminates.

    Parameters
    ----------
    fixed_steps : int
        Maximum number of steps before forced termination.
    """

    def __init__(self, fixed_steps: int = 50):
        self.fixed_steps = fixed_steps

    @property
    def name(self) -> str:
        return f"fixed_duration(T={self.fixed_steps})"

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
        """Terminate after T_fixed steps or when option naturally terminates."""
        # Check natural termination
        if active_option.termination(state) >= 1.0:
            return True

        # Fixed duration timeout
        if step_count >= self.fixed_steps:
            return True

        return False
