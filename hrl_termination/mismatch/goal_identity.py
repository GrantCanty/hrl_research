"""
Goal-Identity Mismatch — the simplest mismatch signal.

M(s, o, g) = 0 if the option's target matches the current goal,
             1 if it doesn't.

This is the cheapest signal: it fires on any goal change but completely
ignores compatibility (e.g., whether the new goal is on the current path).

Reference: hrl_report.tex Section 9.1 — Student 1.
"""

from __future__ import annotations

from hrl_termination.mismatch.base_mismatch import MismatchDetector
from hrl_termination.mismatch.multi_item import unfulfilled_objective
from hrl_termination.options.base_option import Option


class GoalIdentityMismatch(MismatchDetector):
    """Binary mismatch: does the option target the current goal?"""

    @property
    def name(self) -> str:
        return "goal_identity"

    def compute(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
    ) -> float:
        """
        Returns 0.0 if option targets the current goal, 1.0 otherwise.

        Under a set-valued objective (multi-item track) the option is
        "on-objective" whenever its target is any still-required item, since
        the order is unordered.
        """
        unfulfilled = unfulfilled_objective(state)
        if unfulfilled is not None:
            if not unfulfilled:
                return 0.0  # Order already complete — nothing to mismatch with.
            return 0.0 if active_option.target_goal in unfulfilled else 1.0

        if active_option.target_goal == current_goal:
            return 0.0
        return 1.0
