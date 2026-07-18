"""
Strategy 4: Value-Based Termination.

β(s, o, g) = 1[Q_g(s, o_new) - ζ > Q_g(s, o)]

The agent terminates when the estimated value of switching to the best
alternative under the new goal exceeds the value of continuing, net of
a deliberation cost ζ. Uses BFS distances as exact Q-value proxies.

Reference: hrl_report.tex Section 9.2 — Strategy 4.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from hrl_termination.options.base_option import Option
from hrl_termination.options.navigate_to import NavigateToOption
from hrl_termination.termination.base_termination import TerminationStrategy


class ValueBasedTermination(TerminationStrategy):
    """
    Value-based termination with deliberation cost ζ.

    Terminates when: Q_g(s, o_new) - ζ > Q_g(s, o)

    Where Q_g is computed using BFS distances:
      Q_g(s, o) = -dist(agent→option_target→goal)  [continue current]
      Q_g(s, o_new) = -dist(agent→goal)             [switch to best]

    Parameters
    ----------
    deliberation_cost : float
        The switching cost ζ. Higher values favour stability (less switching).
        ζ = 0 is equivalent to "switch whenever beneficial".
    """

    def __init__(self, deliberation_cost: float = 2.0):
        self.deliberation_cost = deliberation_cost

    @property
    def name(self) -> str:
        return f"value_based(ζ={self.deliberation_cost})"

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
        Terminate when switching value exceeds continuing value + ζ.
        """
        # Check natural termination
        if active_option.termination(state) >= 1.0:
            return True

        # If option already targets the right goal, no need to switch
        if active_option.target_goal == current_goal:
            return False

        agent_pos = state["agent_pos"]
        key_positions = state["key_positions"]
        walkable = state["walkable"]

        goal_pos = key_positions.get(current_goal)
        option_target_pos = key_positions.get(active_option.target_goal)

        if goal_pos is None:
            return False

        # Q_g(s, o_new): value of switching — go directly to goal
        # (negative distance, so higher = better)
        q_switch = -NavigateToOption.bfs_distance(agent_pos, goal_pos, walkable)

        # Q_g(s, o): value of continuing — finish current option then go to goal
        if option_target_pos is not None:
            dist_continue = (
                NavigateToOption.bfs_distance(agent_pos, option_target_pos, walkable)
                + NavigateToOption.bfs_distance(option_target_pos, goal_pos, walkable)
            )
        else:
            dist_continue = NavigateToOption.bfs_distance(agent_pos, goal_pos, walkable)
        q_continue = -dist_continue

        # Terminate if: Q_switch - ζ > Q_continue
        return (q_switch - self.deliberation_cost) > q_continue
