"""
Meta-policy: policy over options π_Ω(o | s).

The meta-policy selects which option to execute next after the previous
option terminates. The initial implementation is a simple greedy policy
that always picks the option matching the current goal.

Reference: hrl_report.tex Section 8.1 — Environment Specification.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional

from hrl_termination.options.base_option import Option
from hrl_termination.options.navigate_to import NavigateToOption


class MetaPolicy(ABC):
    """Abstract base class for the policy over options."""

    @abstractmethod
    def select_option(
        self,
        state: dict,
        current_goal: str,
        available_options: Dict[str, Option],
    ) -> Option:
        """
        Select an option to execute.

        Parameters
        ----------
        state : dict
            Grid state from env.get_grid_state().
        current_goal : str
            The currently active goal colour.
        available_options : dict
            Mapping from goal colour to Option instance.

        Returns
        -------
        Option
            The selected option.
        """


class GreedyMetaPolicy(MetaPolicy):
    """
    Greedy meta-policy: always selects the option matching the current goal.

    When g = "red", selects NavigateTo(red).
    This is the natural choice for our experimental setup where each option
    corresponds to exactly one goal colour.
    """

    def select_option(
        self,
        state: dict,
        current_goal: str,
        available_options: Dict[str, Option],
    ) -> Option:
        """Select the option that targets the current goal."""
        if current_goal in available_options:
            option = available_options[current_goal]
            option.reset()  # Reset internal state for fresh execution
            return option

        # Fallback: if no matching option, pick the first available
        first_option = next(iter(available_options.values()))
        first_option.reset()
        return first_option
