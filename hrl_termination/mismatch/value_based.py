"""
Value-Based Mismatch.

M(s, o, g) = V_g(s) - Q_g(s, o)

Uses BFS step counts as a proxy for value. In this gridworld,
value ≈ -steps_remaining, so:

  V_g(s) = -BFS_dist(agent_pos, goal_pos)       [best option for g]
  Q_g(s, o) = -(BFS_dist(agent_pos, option_target) +
                BFS_dist(option_target, goal_pos))  [continuing option o]

M > 0 means switching to the best option would be better.
M = 0 means the current option is already optimal for the goal.
M < 0 is theoretically impossible (best ≥ current).

Reference: hrl_report.tex Section 9.1 — Student 1.
"""

from __future__ import annotations

from hrl_termination.mismatch.base_mismatch import MismatchDetector
from hrl_termination.options.base_option import Option
from hrl_termination.options.navigate_to import NavigateToOption


class ValueBasedMismatch(MismatchDetector):
    """
    Value-based mismatch using BFS distances as exact value proxies.

    M(s, o, g) = V_g(s) - Q_g(s, o) ≥ 0.

    This is the "wasted steps" if you continue the current option and
    then switch, versus switching immediately.
    """

    @property
    def name(self) -> str:
        return "value_based"

    def compute(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
    ) -> float:
        """
        Compute M(s, o, g) = V_g(s) - Q_g(s, o).

        Both are computed using BFS shortest-path distances.
        Result is in units of "extra grid steps" wasted by continuing.
        """
        agent_pos = state["agent_pos"]
        key_positions = state["key_positions"]
        walkable = state["walkable"]

        goal_pos = key_positions.get(current_goal)
        option_target_pos = key_positions.get(active_option.target_goal)

        if goal_pos is None or option_target_pos is None:
            return 1.0

        # V_g(s): best possible — go directly to the goal
        dist_to_goal = NavigateToOption.bfs_distance(agent_pos, goal_pos, walkable)

        # Q_g(s, o): continue option o, then go to goal
        if active_option.target_goal == current_goal:
            # Option already targets the correct goal
            dist_via_option = dist_to_goal
        else:
            dist_to_option_target = NavigateToOption.bfs_distance(
                agent_pos, option_target_pos, walkable
            )
            dist_option_target_to_goal = NavigateToOption.bfs_distance(
                option_target_pos, goal_pos, walkable
            )
            dist_via_option = dist_to_option_target + dist_option_target_to_goal

        if dist_to_goal == float("inf") or dist_via_option == float("inf"):
            return 1.0

        # M = V_g - Q_g; since V = -dist, M = (-dist_to_goal) - (-dist_via_option)
        #                                    = dist_via_option - dist_to_goal
        mismatch = dist_via_option - dist_to_goal
        max_dist = max(1.0, float((state.get("width", 13) - 2) + (state.get("height", 13) - 2)))
        return min(1.0, max(0.0, float(mismatch)) / max_dist)
