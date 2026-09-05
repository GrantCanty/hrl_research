"""
Value-Based Mismatch.

M(s, o, g) = V_g(s) - Q_g(s, o)

Uses primitive-action counts as a proxy for value. In this gridworld,
value ≈ -actions_remaining, so:

  V_g(s) = -action_dist(agent, goal)             [best option for g]
  Q_g(s, o) = -(action_dist(agent, option_target) +
                action_dist(option_target, goal))  [continuing option o]

An action distance charges the turns and the terminal pickup that a cell path
never charges, so M is the number of *primitive actions* wasted by continuing.

M > 0 means switching to the best option would be better.
M = 0 means the current option is already optimal for the goal.
M < 0 is theoretically impossible (best ≥ current).

Reference: hrl_report.tex Section 9.1 — Student 1.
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


class ValueBasedMismatch(MismatchDetector):
    """
    Value-based mismatch using primitive-action distances as exact value proxies.

    M(s, o, g) = V_g(s) - Q_g(s, o) ≥ 0.

    This is the "wasted actions" if you continue the current option and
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

        Both are computed using primitive-action shortest-path distances
        (turns, forward moves and the terminal pickup).  Result is normalised
        by the interior grid diameter plus a few actions of slack for the turns
        and pickup, so it stays in [0, 1] without flattening the useful range.
        """
        agent_pos = state["agent_pos"]
        agent_dir = state.get("agent_dir")
        key_positions = state["key_positions"]
        walkable = state["walkable"]
        blocked = key_obstacles(state)

        unfulfilled = unfulfilled_objective(state)
        if unfulfilled is not None:
            return self._compute_multi_item(
                agent_pos, agent_dir, unfulfilled, active_option.target_goal,
                key_positions, walkable, blocked, action_normalizer(state),
            )

        goal_pos = key_positions.get(current_goal)
        option_target_pos = key_positions.get(active_option.target_goal)

        if goal_pos is None or option_target_pos is None:
            return 1.0

        # V_g(s): best possible — go directly to the goal
        dist_to_goal = action_distance(
            agent_pos, agent_dir, goal_pos, walkable, blocked
        )

        # Q_g(s, o): continue option o, then go to goal.  The second leg starts
        # on the option target's cell, whose arrival heading depends on the
        # route taken, so it is charged its cheapest heading.
        if active_option.target_goal == current_goal:
            # Option already targets the correct goal
            dist_via_option = dist_to_goal
        else:
            dist_to_option_target = action_distance(
                agent_pos, agent_dir, option_target_pos, walkable, blocked
            )
            dist_option_target_to_goal = action_distance(
                option_target_pos, None, goal_pos, walkable, blocked
            )
            if (
                dist_to_option_target >= UNREACHABLE
                or dist_option_target_to_goal >= UNREACHABLE
            ):
                return 1.0
            dist_via_option = dist_to_option_target + dist_option_target_to_goal

        if dist_to_goal >= UNREACHABLE or dist_via_option >= UNREACHABLE:
            return 1.0

        # M = V_g - Q_g; since V = -dist, M = (-dist_to_goal) - (-dist_via_option)
        #                                    = dist_via_option - dist_to_goal
        mismatch = dist_via_option - dist_to_goal
        return min(1.0, max(0.0, float(mismatch)) / action_normalizer(state))

    @staticmethod
    def _compute_multi_item(
        agent_pos,
        agent_dir,
        unfulfilled,
        option_target_color: str,
        key_positions: dict,
        walkable,
        blocked,
        max_dist: float,
    ) -> float:
        """Normalised action detour incurred by finishing an off-objective option.

        ``M = [d(agent→target) + d(target→nearest required)] − d(agent→nearest
        required)``, i.e. ``V_G(s) − Q_G(s, o)`` when the objective is the set
        ``G`` of outstanding items and value is negative action distance.  It is
        0 when the option's own target is still required, and ≥ 0 otherwise by
        the triangle inequality.
        """
        if not unfulfilled:
            return 0.0
        if option_target_color in unfulfilled:
            return 0.0

        target_pos = key_positions.get(option_target_color)
        if target_pos is None:
            return 1.0  # Option's key is gone — maximum mismatch.

        _, dist_agent_to_best = nearest_item_actions(
            agent_pos, agent_dir, unfulfilled, key_positions, walkable, blocked
        )
        _, dist_target_to_best = nearest_item_actions(
            target_pos, None, unfulfilled, key_positions, walkable, blocked
        )
        dist_agent_to_target = action_distance(
            agent_pos, agent_dir, target_pos, walkable, blocked
        )

        if (
            dist_agent_to_best >= UNREACHABLE
            or dist_target_to_best >= UNREACHABLE
            or dist_agent_to_target >= UNREACHABLE
        ):
            return 1.0

        detour = dist_agent_to_target + dist_target_to_best - dist_agent_to_best
        return min(1.0, max(0.0, float(detour)) / max_dist)
