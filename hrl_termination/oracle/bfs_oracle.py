"""
Legacy grid-distance BFS diagnostic.

This module counts grid-cell moves only. It deliberately does not count turns,
pickup actions, or waiting, and therefore must not be used as the primitive-
action regret baseline. The active single-goal runner uses
``run_clairvoyant_oracle`` instead.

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
    Legacy shortest-grid-path diagnostic.

    The diagnostic computes the minimum number of grid-cell moves needed to
    reach the correct key, accounting for goal changes at known times.  Its
    values are not comparable to primitive-action episode lengths.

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
            if path is None:
                raise ValueError(
                    f"No grid path from {agent_start_pos} to {initial_target}"
                )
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
        if path_to_original is None:
            raise ValueError(
                f"No grid path from {agent_start_pos} to {initial_target}"
            )

        # The oracle's position at t* — it would have been walking optimally
        # toward the original goal. Its position is the goal_change_step-th
        # cell along the BFS path (or the end if the path is shorter).
        if agent_path_at_change is not None:
            oracle_pos_at_change = agent_path_at_change
            steps_before = goal_change_step
        elif goal_change_step < len(path_to_original):
            # The path excludes the start: after k completed grid moves the
            # position is path[k - 1]. A change at step zero occurs at start.
            steps_before = max(0, goal_change_step)
            oracle_pos_at_change = (
                agent_start_pos
                if steps_before == 0
                else path_to_original[steps_before - 1]
            )
        else:
            # Oracle would have reached the goal before the change
            oracle_pos_at_change = initial_target
            steps_before = len(path_to_original)

        # Path from oracle's position at t* to the new goal
        final_target = key_positions[final_goal]
        path_to_new = NavigateToOption._bfs_path(
            oracle_pos_at_change, final_target, walkable
        )
        if path_to_new is None:
            raise ValueError(
                f"No grid path from {oracle_pos_at_change} to {final_target}"
            )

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
