"""
Successor Feature / Representation Cosine Mismatch Detector.

Implements representation-distance goal mismatch based on Successor Features
and transfer reinforcement learning (Barreto et al., 2017; Borsa et al., 2018).

Constructs feature representations φ(c) for target items containing normalized
spatial coordinates and goal-identity encodings:
    sim(φ(o), φ(g)) = (φ(o) · φ(g)) / (||φ(o)|| * ||φ(g)||)
    M_SF(s, o, g) = 1.0 - sim(φ(o), φ(g)) ∈ [0, 1]

Reference:
- Barreto, A., et al. (2017). Successor Features for Transfer in Reinforcement Learning. NeurIPS.
- Borsa, D., et al. (2018). Universal Successor Features Approximators. ICLR.
- hrl_report.tex Section 9.1 — Student 1: Goal-Aware Option Monitoring.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from hrl_termination.envs.dynamic_goal_env import GOAL_COLORS
from hrl_termination.mismatch.base_mismatch import MismatchDetector
from hrl_termination.mismatch.multi_item import unfulfilled_objective
from hrl_termination.options.base_option import Option


class SuccessorFeatureCosineDetector(MismatchDetector):
    """
    Representation cosine distance mismatch detector.

    Measures alignment between the active option's target and the goal in
    normalized spatial + goal-attribute representation space.
    """

    def __init__(self, color_order: Optional[List[str]] = None) -> None:
        self.colors = list(color_order or GOAL_COLORS)

    @property
    def name(self) -> str:
        return "successor_cosine"

    def _encode_item(
        self,
        color: str,
        pos: Optional[Tuple[int, int]],
        width: int,
        height: int,
    ) -> np.ndarray:
        """Construct feature vector φ(item) = [norm_x, norm_y, one_hot_color]."""
        color_vec = np.zeros(len(self.colors), dtype=np.float32)
        if color in self.colors:
            color_vec[self.colors.index(color)] = 1.0

        if pos is None:
            # Unreachable / missing item
            pos_vec = np.array([0.0, 0.0], dtype=np.float32)
        else:
            w_norm = max(1, width - 1)
            h_norm = max(1, height - 1)
            pos_vec = np.array([pos[0] / w_norm, pos[1] / h_norm], dtype=np.float32)

        # Weight spatial and attribute components
        return np.concatenate([pos_vec, color_vec])

    @staticmethod
    def _cosine_distance(u: np.ndarray, v: np.ndarray) -> float:
        """Compute cosine distance 1 - cos(u, v) ∈ [0, 1]."""
        norm_u = float(np.linalg.norm(u))
        norm_v = float(np.linalg.norm(v))
        if norm_u < 1e-7 or norm_v < 1e-7:
            return 1.0
        cos_sim = float(np.dot(u, v) / (norm_u * norm_v))
        cos_sim = max(0.0, min(1.0, cos_sim))
        return 1.0 - cos_sim

    def compute(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
    ) -> float:
        """Compute normalized representation cosine mismatch M ∈ [0, 1]."""
        key_positions = state.get("key_positions", {})
        width = state.get("width", 8)
        height = state.get("height", 8)

        target = getattr(active_option, "target_goal", None)
        if target is None:
            return 1.0

        target_pos = key_positions.get(target)
        if target_pos is None:
            return 1.0  # Key missing / already collected

        phi_opt = self._encode_item(target, target_pos, width, height)

        unfulfilled = unfulfilled_objective(state)
        if unfulfilled is not None:
            # Multi-item: if active option serves an unfulfilled item, mismatch is 0
            if target in unfulfilled:
                return 0.0
            # Otherwise compute min cosine distance to any remaining unfulfilled target
            min_dist = 1.0
            for g_col in unfulfilled:
                g_pos = key_positions.get(g_col)
                phi_g = self._encode_item(g_col, g_pos, width, height)
                dist = self._cosine_distance(phi_opt, phi_g)
                if dist < min_dist:
                    min_dist = dist
            return float(min_dist)

        # Single goal
        if target == current_goal:
            return 0.0

        goal_pos = key_positions.get(current_goal)
        if goal_pos is None:
            return 1.0

        phi_goal = self._encode_item(current_goal, goal_pos, width, height)
        return float(self._cosine_distance(phi_opt, phi_goal))
