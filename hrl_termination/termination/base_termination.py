"""
Abstract base class for termination strategies β(s, o, g).

The termination strategy decides whether to continue or terminate the
active option, given the current state, option, goal, and mismatch signal.
This is the objective-aware termination studied in this project — distinct
from the option's native β_o(s).

Reference: hrl_report.tex Section 9.2 — Student 2.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from hrl_termination.options.base_option import Option


class TerminationStrategy(ABC):
    """
    Abstract base class for objective-aware termination strategies.

    Subclasses implement should_terminate(), which returns True if the
    active option should be terminated at this step.
    """

    @abstractmethod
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
        Decide whether to terminate the active option.

        Parameters
        ----------
        state : dict
            Grid state from env.get_grid_state().
        active_option : Option
            The currently executing option.
        current_goal : str
            The current goal colour.
        mismatch_signal : float
            M(s, o, g) from the mismatch detector.
        step_count : int
            Number of steps the current option has been executing.
        goal_changed : bool
            Whether the goal changed at this very step.
        **kwargs
            Additional strategy-specific parameters.

        Returns
        -------
        bool
            True if the option should be terminated.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for logging and plotting."""

    def reset(self) -> None:
        """
        Reset internal state at the start of an episode.

        Override in subclasses that maintain state across steps
        (e.g., learned termination with episodic buffers).
        """
        pass
