"""
BFS Oracle: ground-truth optimal agent for regret computation.

The oracle agent always knows the current goal and immediately replans
via BFS upon any goal change, with zero deliberation cost. Its step count
serves as the baseline for computing regret:

    regret = agent_steps - oracle_steps

Reference: hrl_report.tex Section 9.2 — Evaluation Metrics for Student 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from hrl_termination.options.navigate_to import NavigateToOption


@dataclass
class OracleResult:
    """Result of an oracle computation for a single episode."""
    total_steps: int
    steps_before_change: int
    steps_after_change: int
    path_before_change: List[Tuple[int, int]]
    path_after_change: List[Tuple[int, int]]
    change_step: Optional[int]
    original_goal: str
    final_goal: str


class BFSOracle:
    """
    Ground-truth optimal agent using BFS shortest-path planning.

    The oracle computes the minimum number of grid steps needed to
    reach the correct key, accounting for goal changes at known times.
    It serves as the regret baseline.

    Note: This computes the optimal *grid-cell path length*, not the
    number of MiniGrid primitive actions (which includes rotations).
    For regret comparison, we use grid-cell distance as a proxy since
    rotations are a fixed overhead per direction change.
    """

    @staticmethod
    def compute_optimal(
        walkable: np.ndarray,
        agent_start_pos: Tuple[int, int],
        key_positions: Dict[str, Tuple[int, int]],
        initial_goal: str,
        goal_change_step: Optional[int] = None,
        final_goal: Optional[str] = None,
        agent_path_at_change: Optional[Tuple[int, int]] = None,
    ) -> OracleResult:
        """
        Compute the oracle's optimal step count for an episode.

        Parameters
        ----------
        walkable : 2D bool array
            Grid passability map.
        agent_start_pos : (x, y)
            Agent's starting position.
        key_positions : dict
            Mapping from colour → (x, y) for each key.
        initial_goal : str
            The goal at episode start.
        goal_change_step : int or None
            Step at which the goal changed (None if no change).
        final_goal : str or None
            The new goal after the change (None if no change).
        agent_path_at_change : (x, y) or None
            Agent's position at the moment of goal change.
            If None, we approximate using the BFS path at the change step.

        Returns
        -------
        OracleResult
            Contains the optimal step counts and paths.
        """
        initial_target = key_positions[initial_goal]

        if goal_change_step is None or final_goal is None:
            # No goal change — straight BFS to initial goal
            path = NavigateToOption._bfs_path(
                agent_start_pos, initial_target, walkable
            )
            path = path or []
            return OracleResult(
                total_steps=len(path),
                steps_before_change=len(path),
                steps_after_change=0,
                path_before_change=path,
                path_after_change=[],
                change_step=None,
                original_goal=initial_goal,
                final_goal=initial_goal,
            )

        # With goal change: oracle walks toward initial goal until t*,
        # then immediately replans to the new goal.

        # Path from start to original goal
        path_to_original = NavigateToOption._bfs_path(
            agent_start_pos, initial_target, walkable
        )
        path_to_original = path_to_original or []

        # The oracle's position at t* — it would have been walking optimally
        # toward the original goal. Its position is the goal_change_step-th
        # cell along the BFS path (or the end if the path is shorter).
        if agent_path_at_change is not None:
            oracle_pos_at_change = agent_path_at_change
            steps_before = goal_change_step
        elif goal_change_step < len(path_to_original):
            oracle_pos_at_change = path_to_original[goal_change_step]
            steps_before = goal_change_step
        else:
            # Oracle would have reached the goal before the change
            oracle_pos_at_change = initial_target
            steps_before = len(path_to_original)

        # Path from oracle's position at t* to the new goal
        final_target = key_positions[final_goal]
        path_to_new = NavigateToOption._bfs_path(
            oracle_pos_at_change, final_target, walkable
        )
        path_to_new = path_to_new or []

        return OracleResult(
            total_steps=steps_before + len(path_to_new),
            steps_before_change=steps_before,
            steps_after_change=len(path_to_new),
            path_before_change=path_to_original[:steps_before],
            path_after_change=path_to_new,
            change_step=goal_change_step,
            original_goal=initial_goal,
            final_goal=final_goal,
        )

    @staticmethod
    def compute_distance(
        walkable: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> int:
        """
        Compute BFS shortest-path distance between two positions.

        Returns grid-cell distance, or 9999 if unreachable.
        """
        return NavigateToOption.bfs_distance(start, goal, walkable)

    @staticmethod
    def compute_all_distances(
        walkable: np.ndarray,
        agent_pos: Tuple[int, int],
        key_positions: Dict[str, Tuple[int, int]],
    ) -> Dict[str, int]:
        """
        Compute BFS distances from the agent to all keys.

        Returns
        -------
        dict
            Mapping from colour → distance.
        """
        return {
            color: NavigateToOption.bfs_distance(agent_pos, pos, walkable)
            for color, pos in key_positions.items()
        }
