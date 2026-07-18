"""
Geometric / Feature-Based Mismatch.

Computes the normalised distance between the option's target key and the
current goal's key. Captures partial compatibility: if the new goal is
near the option's target (or on the path), the mismatch is low.

M(s, o, g) = manhattan_dist(option_target_pos, goal_pos) / grid_diagonal

Reference: hrl_report.tex Section 9.1 — Student 1.
"""

from __future__ import annotations

import math
from typing import Tuple

from hrl_termination.mismatch.base_mismatch import MismatchDetector
from hrl_termination.options.base_option import Option


class GeometricMismatch(MismatchDetector):
    """
    Distance-based mismatch between the option's target and the goal.

    Normalised by the grid diagonal to produce M ∈ [0, 1].
    """

    @property
    def name(self) -> str:
        return "geometric"

    def compute(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
    ) -> float:
        """
        Compute normalised Manhattan distance between option target
        and goal position.

        Returns 0 if they coincide (option is perfectly aligned with goal),
        up to ~1 if they are at opposite corners.
        """
        key_positions = state["key_positions"]
        width = state["width"]
        height = state["height"]

        option_target_pos = key_positions.get(active_option.target_goal)
        goal_pos = key_positions.get(current_goal)

        if option_target_pos is None or goal_pos is None:
            return 1.0  # Key missing — maximum mismatch

        if option_target_pos == goal_pos:
            return 0.0

        # Manhattan distance normalised by grid diagonal
        dist = abs(option_target_pos[0] - goal_pos[0]) + abs(
            option_target_pos[1] - goal_pos[1]
        )
        max_dist = (width - 1) + (height - 1)  # Maximum Manhattan distance
        if max_dist == 0:
            return 0.0

        return dist / max_dist
