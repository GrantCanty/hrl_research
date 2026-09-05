"""
Strategy 4: Value-Based Termination.

β(s, o, g) = 1[Q_g(s, o_new) - ζ > Q_g(s, o)]

The agent terminates when the estimated value of switching to the best
alternative under the new goal exceeds the value of continuing, net of
a deliberation cost ζ.

Q-values are exact negative *primitive-action* distances: a leg costs its
forward moves plus the turns it needs plus the terminal pickup, which is what
the agent actually spends. ζ is therefore "how many primitive actions switching
must save before it is allowed".

Reference: hrl_report.tex Section 9.2 — Strategy 4.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from hrl_termination.mismatch.multi_item import (
    UNREACHABLE,
    action_distance,
    key_obstacles,
    nearest_item_actions,
    unfulfilled_objective,
)
from hrl_termination.options.base_option import Option
from hrl_termination.termination.base_termination import TerminationStrategy


def multi_item_switch_gain(
    state: dict,
    option_target_color: str,
    unfulfilled: list,
) -> Optional[float]:
    """Return ``q_switch − q_continue`` for a set-valued objective.

    Two regimes, matching the fact that the multi-item order is an *unordered*
    set (collecting any outstanding item makes progress):

    * the option's target is still required — continuing means walking to it,
      switching means walking to the closest *other* outstanding item, so
      ``q_continue = −d(agent→target)`` and
      ``q_switch = −min_{u ≠ target} d(agent→u)``;
    * the option's target is no longer required — continuing means finishing an
      obsolete option and only then heading for an outstanding item, so
      ``q_continue = −[d(agent→target) + d(target→nearest)]`` and
      ``q_switch = −d(agent→nearest)`` (the detour formulation).

    ``d`` counts primitive actions (turns, forward moves and the terminal
    pickup), so the returned gain is in the same units as ζ.  The
    ``target→nearest`` leg starts from the cell of a key the agent has just
    collected, so it is charged its cheapest of the four headings.

    Returns ``None`` when the comparison is undefined (order complete, no
    alternative, or unreachable geometry), meaning "do not terminate".
    """
    if not unfulfilled:
        return None

    agent_pos = state["agent_pos"]
    agent_dir = state.get("agent_dir")
    key_positions = state["key_positions"]
    walkable = state["walkable"]
    blocked = key_obstacles(state)

    if option_target_color in unfulfilled:
        target_pos = key_positions.get(option_target_color)
        if target_pos is None:
            return None
        dist_continue = action_distance(
            agent_pos, agent_dir, target_pos, walkable, blocked
        )
        others = [c for c in unfulfilled if c != option_target_color]
        if not others:
            return None
        _, dist_switch = nearest_item_actions(
            agent_pos, agent_dir, others, key_positions, walkable, blocked
        )
        if dist_continue >= UNREACHABLE or dist_switch >= UNREACHABLE:
            return None
        return float(dist_continue - dist_switch)

    # Option target is off-objective: compare against the nearest required item.
    best_color, dist_switch = nearest_item_actions(
        agent_pos, agent_dir, unfulfilled, key_positions, walkable, blocked
    )
    if best_color is None or dist_switch >= UNREACHABLE:
        return None
    target_pos = key_positions.get(option_target_color)
    if target_pos is None:
        # Obsolete option whose key is gone: switching is unambiguously better.
        return float("inf")
    best_pos = key_positions[best_color]
    dist_to_target = action_distance(
        agent_pos, agent_dir, target_pos, walkable, blocked
    )
    dist_target_to_best = action_distance(
        target_pos, None, best_pos, walkable, blocked
    )
    if dist_to_target >= UNREACHABLE or dist_target_to_best >= UNREACHABLE:
        return float("inf")
    dist_continue = dist_to_target + dist_target_to_best
    return float(dist_continue - dist_switch)


class ValueBasedTermination(TerminationStrategy):
    """
    Value-based termination with deliberation cost ζ.

    Terminates when: Q_g(s, o_new) - ζ > Q_g(s, o)

    Where Q_g is computed using primitive-action distances:
      Q_g(s, o) = -dist(agent→option_target→goal)  [continue current]
      Q_g(s, o_new) = -dist(agent→goal)             [switch to best]

    Parameters
    ----------
    deliberation_cost : float
        The switching cost ζ, in primitive actions: how many actions switching
        must save before it is allowed. Higher values favour stability (less
        switching). ζ = 0 is equivalent to "switch whenever beneficial".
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

        # Set-valued objective (multi-item track): compare against the whole
        # outstanding order rather than a single colour.
        unfulfilled = unfulfilled_objective(state)
        if unfulfilled is not None:
            gain = multi_item_switch_gain(
                state, active_option.target_goal, unfulfilled
            )
            if gain is None:
                return False
            return gain > self.deliberation_cost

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

        # Q_g(s, o_new): value of switching — go directly to goal
        # (negative action distance, so higher = better)
        dist_switch = action_distance(
            agent_pos, agent_dir, goal_pos, walkable, blocked
        )
        if dist_switch >= UNREACHABLE:
            return False
        q_switch = -dist_switch

        # Q_g(s, o): value of continuing — finish current option then go to
        # goal.  The second leg starts on the option target's cell, from which
        # the agent's heading depends on the route taken, so it is charged its
        # cheapest heading.
        if option_target_pos is not None:
            leg_one = action_distance(
                agent_pos, agent_dir, option_target_pos, walkable, blocked
            )
            leg_two = action_distance(
                option_target_pos, None, goal_pos, walkable, blocked
            )
            if leg_one >= UNREACHABLE or leg_two >= UNREACHABLE:
                return True
            dist_continue = leg_one + leg_two
        else:
            dist_continue = dist_switch
        q_continue = -dist_continue

        # Terminate if: Q_switch - ζ > Q_continue
        return (q_switch - self.deliberation_cost) > q_continue
