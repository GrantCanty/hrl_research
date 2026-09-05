"""
Predictive Mismatch.

Predicts the option's terminal state (where the agent will end up if it
completes the current option) and computes the primitive-action distance from
that predicted terminal state to the new goal.

M(s, o, g) = action_dist(terminal_state_of_o, position_of_g)

This captures whether *completing* the current option leaves the agent
well-positioned for the new goal, in the units the agent actually pays: turns,
forward moves and the terminal pickup.

Reference: hrl_report.tex Section 9.1 — Student 1 (stretch goal).
"""

from __future__ import annotations

from hrl_termination.mismatch.base_mismatch import MismatchDetector
from hrl_termination.mismatch.multi_item import (
    UNREACHABLE,
    action_distance,
    action_normalizer,
    key_obstacles,
    nearest_item_actions,
    unfulfilled_objective,
)
from hrl_termination.options.base_option import Option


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
        Compute M(s, o, g) = action_dist(predicted_terminal_state, goal_pos).

        For NavigateTo options, the predicted terminal state is simply
        the option's target key position.  The leg starts there, and the
        heading the agent arrives with depends on the route it took, so the leg
        is charged its cheapest of the four headings.  Normalised by the
        interior grid diameter plus a few actions of slack for the turns and
        the pickup that a cell route never charges.
        """
        key_positions = state["key_positions"]
        walkable = state["walkable"]
        blocked = key_obstacles(state)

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
            _, dist = nearest_item_actions(
                option_target_pos, None, unfulfilled, key_positions, walkable, blocked
            )
            if dist >= UNREACHABLE:
                return 1.0
            return min(1.0, float(dist) / action_normalizer(state))

        goal_pos = key_positions.get(current_goal)

        if option_target_pos is None or goal_pos is None:
            return 1.0

        if option_target_pos == goal_pos:
            # Completing this option puts us right at the goal
            return 0.0

        # Action distance from the option's terminal state to the goal
        dist = action_distance(option_target_pos, None, goal_pos, walkable, blocked)
        if dist >= UNREACHABLE:
            return 1.0

        return min(1.0, float(dist) / action_normalizer(state))
