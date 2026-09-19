"""
Time-Regularized Interrupting Options (TRIO) Termination Baseline.

Implements duration-regularized option interruption based on Harutyunyan et al.
(2019) and Sutton et al. (1999).

Interruption is permitted when the value gain of switching exceeds a
time-dependent regularization penalty:
    β_TRIO(s, o, g, t) = 1[ Q_g(s, o_new) - Q_g(s, o) > ρ(t, λ) ]
where ρ(t, λ) = c_base * λ^t decays as the active option executes.

Young options face a high penalty to interrupt, preserving temporal abstraction
and preventing option collapse (k -> 1). Older options see ρ(t) decay, permitting
termination if an objective shift has genuinely invalidated the trajectory.

Reference:
- Harutyunyan, A., et al. (2019). Learning with Options that Terminate Off-Policy. NeurIPS.
- Sutton, R. S., Precup, D., & Singh, S. (1999). Between MDPs and semi-MDPs. Artificial Intelligence.
- hrl_report.tex Section 5.1 — Time-Regularized Interruption (TRIO).
"""

from __future__ import annotations

import math
from typing import Any, Optional

from hrl_termination.mismatch.multi_item import (
    UNREACHABLE,
    action_distance,
    key_obstacles,
    unfulfilled_objective,
)
from hrl_termination.options.base_option import Option
from hrl_termination.termination.base_termination import TerminationStrategy
from hrl_termination.termination.value_based import multi_item_switch_gain


class TRIOTermination(TerminationStrategy):
    """
    Time-Regularized Interrupting Options (TRIO) termination strategy.

    Parameters
    ----------
    base_penalty : float
        Base switching penalty c_base (in primitive action units).
    decay_lambda : float
        Regularization decay rate λ ∈ (0, 1). Lower values decay the penalty faster.
    """

    def __init__(
        self,
        base_penalty: float = 6.0,
        decay_lambda: float = 0.85,
    ) -> None:
        self.base_penalty = base_penalty
        self.decay_lambda = max(0.01, min(0.99, decay_lambda))

    @property
    def name(self) -> str:
        return f"trio(c={self.base_penalty},λ={self.decay_lambda})"

    def regularization_penalty(self, step_count: int) -> float:
        """Compute duration penalty ρ(t, λ) = c_base * λ^t."""
        return float(self.base_penalty * (self.decay_lambda ** min(step_count, 25)))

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
        Evaluate β_TRIO: terminate if natural completion or gain > ρ(t, λ).
        """
        # Natural option termination
        if float(active_option.termination(state)) >= 1.0:
            return True

        rho = self.regularization_penalty(step_count)

        # Multi-item set-valued objective
        unfulfilled = unfulfilled_objective(state)
        if unfulfilled is not None:
            gain = multi_item_switch_gain(
                state, active_option.target_goal, unfulfilled
            )
            if gain is None:
                return False
            return gain > rho

        # Single goal
        if active_option.target_goal == current_goal:
            return False

        key_positions = state.get("key_positions", {})
        walkable = state.get("walkable")
        blocked = key_obstacles(state)
        goal_pos = key_positions.get(current_goal)
        option_target_pos = key_positions.get(active_option.target_goal)

        if goal_pos is None:
            return False
        if option_target_pos is None:
            return True  # Obsolete option target missing

        agent_pos = state["agent_pos"]
        agent_dir = state.get("agent_dir")

        dist_switch = action_distance(
            agent_pos, agent_dir, goal_pos, walkable, blocked
        )
        dist_to_target = action_distance(
            agent_pos, agent_dir, option_target_pos, walkable, blocked
        )
        dist_target_to_goal = action_distance(
            option_target_pos, None, goal_pos, walkable, blocked
        )

        if dist_switch >= UNREACHABLE or dist_to_target >= UNREACHABLE:
            return False

        dist_continue = dist_to_target + dist_target_to_goal
        gain = float(dist_continue - dist_switch)

        return gain > rho
