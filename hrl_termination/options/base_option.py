"""
Abstract base class for options in the Options Framework.

An option o = (I_o, π_o, β_o) consists of:
- Initiation set I_o: states where the option can be started
- Intra-option policy π_o: state → action mapping
- Termination function β_o: probability of natural termination

Reference: hrl_report.tex Section 4 — HRL and The Options Framework.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Tuple


class Option(ABC):
    """
    Abstract base class for a Markovian option.

    Subclasses must implement the three components of the options framework
    tuple: initiation_set, policy, and termination.
    """

    @abstractmethod
    def initiation_set(self, state: dict) -> bool:
        """
        Check whether this option is available in the given state.

        Parameters
        ----------
        state : dict
            Grid state from env.get_grid_state().

        Returns
        -------
        bool
            True if the option can be initiated from this state.
        """

    @abstractmethod
    def policy(self, state: dict) -> int:
        """
        Select a primitive action given the current state.

        Parameters
        ----------
        state : dict
            Grid state from env.get_grid_state().

        Returns
        -------
        int
            MiniGrid action index.
        """

    @abstractmethod
    def termination(self, state: dict) -> float:
        """
        Compute the probability of natural termination in this state.

        This is the option's native β_o(s), NOT the objective-aware
        termination β(s, o, g) studied in this project. The objective-aware
        termination is handled by the TerminationStrategy classes.

        Parameters
        ----------
        state : dict
            Grid state from env.get_grid_state().

        Returns
        -------
        float
            Probability in [0, 1].
        """

    @property
    @abstractmethod
    def target_goal(self) -> str:
        """
        The goal colour this option is designed to reach.

        For NavigateTo(red), this returns "red".
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for logging."""

    def reset(self) -> None:
        """
        Reset internal state at the start of option execution.

        Override in subclasses that maintain internal state (e.g., cached
        paths, step counters).
        """
        pass
