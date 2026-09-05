"""
Strategy: Mismatch-Threshold Termination.

β(s, o, g) = 1[M(s, o, g) > τ]

The single strategy that consumes Student 1's detection signal directly and
nothing else: it terminates as soon as the mismatch detector's score crosses a
calibrated threshold τ (in addition to the option's native β_o(s)).  Sweeping τ
traces out the operating points of the detector's ROC curve as termination
behaviour, which is the explicit hand-off described in the proposal.
"""

from __future__ import annotations

from typing import Any

from hrl_termination.options.base_option import Option
from hrl_termination.termination.base_termination import TerminationStrategy


class MismatchThresholdTermination(TerminationStrategy):
    """
    Terminate when the mismatch signal exceeds τ.

    Parameters
    ----------
    threshold : float
        Detection threshold τ. Lower values are more responsive (and more
        false-positive prone); higher values are more stable.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = float(threshold)

    @property
    def name(self) -> str:
        return f"mismatch_threshold(τ={self.threshold:g})"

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
        """Terminate on natural completion, or when M(s, o, g) > τ."""
        if active_option.termination(state) >= 1.0:
            return True
        return float(mismatch_signal) > self.threshold
