"""
Abstract base class for mismatch detection signals M(s, o, g).

M(s, o, g) quantifies the degree to which the active option o, in state s,
remains a sensible course of action under objective g. Higher values indicate
greater mismatch.

Reference: hrl_report.tex Section 7.3 — Formal Statement and
Section 9.1 — Student 1: Goal-Aware Option Monitoring.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from hrl_termination.options.base_option import Option


class MismatchDetector(ABC):
    """
    Abstract base class for mismatch detection signals.

    All detectors implement M(s, o, g) → ℝ, where higher values
    indicate a greater mismatch between the active option and the goal.
    """

    @abstractmethod
    def compute(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
    ) -> float:
        """
        Compute M(s, o, g).

        Parameters
        ----------
        state : dict
            Grid state from env.get_grid_state().
        active_option : Option
            The currently executing option.
        current_goal : str
            The current goal colour.

        Returns
        -------
        float
            Mismatch score. Higher = more mismatched.
        """

    def detect(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
        threshold: float = 0.5,
    ) -> bool:
        """
        Binary mismatch detection: is M above the threshold?

        Parameters
        ----------
        state : dict
            Grid state.
        active_option : Option
            The currently executing option.
        current_goal : str
            The current goal colour.
        threshold : float
            Detection threshold.

        Returns
        -------
        bool
            True if mismatch exceeds the threshold.
        """
        return self.compute(state, active_option, current_goal) > threshold

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for logging and plotting."""
