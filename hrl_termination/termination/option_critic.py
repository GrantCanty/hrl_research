"""
Option-Critic Baseline: Goal-Agnostic Option Termination β(s, o).

Implements the canonical termination formulation of the Option-Critic
architecture (Bacon, Harb, Precup, 2017).

Under standard Option-Critic, termination is modeled strictly as a function
of state and option β(s, o), with no dependence on an external dynamic
objective variable g. As a result, the agent is structurally oblivious to
exogenous goal shifts g_1 -> g_2, continuing its option until the option's
own target is reached or intra-option conditions fire.

Reference:
- Bacon, P.-L., Harb, J., & Precup, D. (2017). The Option-Critic Architecture. AAAI.
- hrl_report.tex Section 3.3 — The Option-Critic Architecture.
- hrl_report.tex Section 9.2 — Strategy 1 & Option-Critic Comparison.
"""

from __future__ import annotations

from typing import Any

from hrl_termination.options.base_option import Option
from hrl_termination.termination.base_termination import TerminationStrategy


class OptionCriticTermination(TerminationStrategy):
    """
    Goal-agnostic Option-Critic termination baseline β(s, o).

    Evaluates termination strictly from state s and active option o.
    Ignores current_goal, goal_changed, and mismatch_signal entirely.
    Terminates when the active option's intra-option condition halts.
    """

    def __init__(self, intra_option_threshold: float = 1.0) -> None:
        self.intra_option_threshold = intra_option_threshold

    @property
    def name(self) -> str:
        return "option_critic"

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
        Evaluate β_OC(s, o). Invariant to current_goal and goal_changed.
        """
        return float(active_option.termination(state)) >= self.intra_option_threshold
