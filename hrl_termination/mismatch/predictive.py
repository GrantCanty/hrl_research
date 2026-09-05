"""
Predictive Mismatch.

Predicts the option's terminal state (where the agent will end up if it
completes the current option) and computes the BFS distance from that
predicted terminal state to the new goal.

M(s, o, g) = BFS_dist(terminal_state_of_o, position_of_g)

This captures whether *completing* the current option leaves the agent
well-positioned for the new goal.

Reference: hrl_report.tex Section 9.1 — Student 1 (stretch goal).
"""

from __future__ import annotations

from hrl_termination.mismatch.base_mismatch import MismatchDetector
from hrl_termination.mismatch.multi_item import (
    UNREACHABLE,
    nearest_item,
    normalizer,
    unfulfilled_objective,
)
from hrl_termination.options.base_option import Option
from hrl_termination.options.navigate_to import NavigateToOption


class PredictiveMismatch(MismatchDetector):
    """
    Predictive mismatch: how far from the new goal will the agent be
    after completing the current option?

    For scripted NavigateTo options, the terminal state is the target
    key's position (since the option navigates there deterministically).
    """

    @property
    def name(self) -> str:
        return "predictive"

    def compute(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
    ) -> float:
        """
        Compute M(s, o, g) = BFS_dist(predicted_terminal_state, goal_pos).

        For NavigateTo options, the predicted terminal state is simply
        the option's target key position.
        """
        key_positions = state["key_positions"]
        walkable = state["walkable"]

        # Predicted terminal state = where the option will end
        option_target_pos = key_positions.get(active_option.target_goal)

        unfulfilled = unfulfilled_objective(state)
        if unfulfilled is not None:
            # Set-valued objective: how far is the option's terminal state from
            # the closest still-required key?  Zero when the option's own target
            # is still required (it is its own nearest required key).
            if not unfulfilled:
                return 0.0
            if option_target_pos is None:
                return 1.0
            _, dist = nearest_item(
                option_target_pos, unfulfilled, key_positions, walkable
            )
            if dist >= UNREACHABLE:
                return 1.0
            return min(1.0, float(dist) / normalizer(state))

        goal_pos = key_positions.get(current_goal)

        if option_target_pos is None or goal_pos is None:
            return 1.0

        if option_target_pos == goal_pos:
            # Completing this option puts us right at the goal
            return 0.0

        # BFS distance from option's terminal state to the goal
        dist = NavigateToOption.bfs_distance(option_target_pos, goal_pos, walkable)
        if dist == float("inf"):
            return 1.0

        max_dist = max(1.0, float((state.get("width", 13) - 2) + (state.get("height", 13) - 2)))
        return min(1.0, float(dist) / max_dist)
