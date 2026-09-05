"""
Strategy 6: Deliberation-Cost Termination.

Extends Strategy 4 with an adaptive deliberation cost ζ_adaptive that
accounts for:
- Complexity of replanning (BFS cost)
- Number of option switches already made this episode
- Distance already traveled under current option (momentum)

Q-values are exact negative *primitive-action* distances, so ζ_adaptive and all
of its coefficients are in primitive actions.

Reference: hrl_report.tex Section 9.2 — Strategy 6.
"""

from __future__ import annotations

from typing import Any

from hrl_termination.mismatch.multi_item import (
    UNREACHABLE,
    action_distance,
    key_obstacles,
    unfulfilled_objective,
)
from hrl_termination.options.base_option import Option
from hrl_termination.termination.base_termination import TerminationStrategy
from hrl_termination.termination.value_based import multi_item_switch_gain


class DeliberationCostTermination(TerminationStrategy):
    """
    Adaptive deliberation-cost termination.

    Terminates when: Q_g(s, o_new) - ζ_adaptive > Q_g(s, o)

    Where ζ_adaptive = ζ_base + α * steps_executed + β_coef * num_switches

    Parameters
    ----------
    base_cost : float
        Base deliberation cost ζ_base, in primitive actions.
    step_penalty : float
        Coefficient α for the step-based penalty (momentum).
        Higher values make the agent more reluctant to switch after
        investing many steps in the current option.
    switch_penalty : float
        Coefficient β for the switch-count penalty.
        Higher values discourage frequent switching within an episode.
    """

    def __init__(
        self,
        base_cost: float = 2.0,
        step_penalty: float = 0.1,
        switch_penalty: float = 1.0,
    ):
        self.base_cost = base_cost
        self.step_penalty = step_penalty
        self.switch_penalty = switch_penalty
        self._num_switches: int = 0

    @property
    def name(self) -> str:
        return (
            f"deliberation_cost(ζ={self.base_cost},"
            f"α={self.step_penalty},β={self.switch_penalty})"
        )

    def reset(self) -> None:
        """Reset the switch counter at episode start."""
        self._num_switches = 0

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
        Terminate when switching value exceeds continuing value + ζ_adaptive.
        """
        # Check natural termination
        if active_option.termination(state) >= 1.0:
            self._num_switches += 1
            return True

        # Compute adaptive deliberation cost
        zeta_adaptive = (
            self.base_cost
            + self.step_penalty * step_count
            + self.switch_penalty * self._num_switches
        )

        # Set-valued objective (multi-item track): compare against the whole
        # outstanding order rather than a single colour.  See
        # ``multi_item_switch_gain`` for the two regimes.
        unfulfilled = unfulfilled_objective(state)
        if unfulfilled is not None:
            gain = multi_item_switch_gain(
                state, active_option.target_goal, unfulfilled
            )
            if gain is None:
                return False
            should_switch = gain > zeta_adaptive
            if should_switch:
                self._num_switches += 1
            return should_switch

        # If option already targets the right goal, no need to switch
        if active_option.target_goal == current_goal:
            return False

        agent_pos = state["agent_pos"]
        agent_dir = state.get("agent_dir")
        key_positions = state["key_positions"]
        walkable = state["walkable"]
        blocked = key_obstacles(state)

        goal_pos = key_positions.get(current_goal)
        option_target_pos = key_positions.get(active_option.target_goal)

        if goal_pos is None:
            return False

        # Q_g(s, o_new): value of switching
        dist_switch = action_distance(
            agent_pos, agent_dir, goal_pos, walkable, blocked
        )
        if dist_switch >= UNREACHABLE:
            return False
        q_switch = -dist_switch

        # Q_g(s, o): value of continuing.  The second leg starts on the option
        # target's cell, whose arrival heading depends on the route taken, so
        # it is charged its cheapest heading.
        unreachable_continue = False
        if option_target_pos is not None:
            leg_one = action_distance(
                agent_pos, agent_dir, option_target_pos, walkable, blocked
            )
            leg_two = action_distance(
                option_target_pos, None, goal_pos, walkable, blocked
            )
            unreachable_continue = (
                leg_one >= UNREACHABLE or leg_two >= UNREACHABLE
            )
            dist_continue = leg_one + leg_two
        else:
            dist_continue = dist_switch
        q_continue = -dist_continue

        # Terminate if: Q_switch - ζ_adaptive > Q_continue
        should_switch = unreachable_continue or (q_switch - zeta_adaptive) > q_continue
        if should_switch:
            self._num_switches += 1
        return should_switch
