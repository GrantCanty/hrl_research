"""
Custom MiniGrid environment with dynamic mid-episode goal changes.

The agent operates in an N×N grid containing K coloured keys. The overarching
objective (which key to reach) can change mid-episode via a configurable
GoalChangeGenerator. This is the core shared infrastructure for the
Objective-Aware Option Termination research project.

Reference: hrl_report.tex Section 8 — Experimental Design: MiniGrid with
Dynamic Goals.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Key, Wall
from minigrid.minigrid_env import MiniGridEnv

from hrl_termination.envs.goal_change_generator import (
    ChangeFrequency,
    ChangeSeverity,
    GoalChangeEvent,
    GoalChangeGenerator,
    TriggerMode,
)


# Colour palette for keys — matches MiniGrid's built-in colour names
GOAL_COLORS = ["red", "blue", "green", "yellow"]


class DynamicGoalEnv(MiniGridEnv):
    """
    MiniGrid environment with dynamic goal changes.

    The environment places K coloured keys on an N×N grid. The agent must
    navigate to and pick up the key matching the *current* goal. The goal
    can change mid-episode via the GoalChangeGenerator.

    Parameters
    ----------
    grid_size : int
        Width and height of the square grid (default 8).
    num_keys : int
        Number of coloured keys to place (default 4, max 4).
    key_positions : list of (int, int) or "random"
        Fixed positions for each key, or "random" for randomised placement.
    max_steps : int
        Maximum steps before the episode times out.
    goal_change_config : dict
        Keyword arguments for the GoalChangeGenerator.
    seed : int or None
        Random seed for reproducibility.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        grid_size: int = 8,
        num_keys: int = 4,
        key_positions: Any = "random",
        max_steps: int = 100,
        goal_change_config: Optional[dict] = None,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        **kwargs,
    ):
        assert 2 <= num_keys <= len(GOAL_COLORS), (
            f"num_keys must be between 2 and {len(GOAL_COLORS)}, got {num_keys}"
        )

        self.num_keys = num_keys
        self._key_positions_config = key_positions
        self.goal_colors = GOAL_COLORS[:num_keys]
        self._goal_change_config = goal_change_config or {}
        self._seed = seed

        # Will be set during _gen_grid
        self.key_positions: Dict[str, Tuple[int, int]] = {}
        self.current_goal: str = ""
        self.goal_changed_this_step: bool = False
        self.goal_change_event: Optional[GoalChangeEvent] = None
        self.goal_change_history: List[GoalChangeEvent] = []

        # Goal-change generator (created in reset, once key positions are known)
        self._goal_generator: Optional[GoalChangeGenerator] = None

        mission_space = MissionSpace(mission_func=lambda: "reach the goal key")

        super().__init__(
            mission_space=mission_space,
            grid_size=grid_size,
            max_steps=max_steps,
            see_through_walls=True,  # Fully observable
            render_mode=render_mode,
            **kwargs,
        )

        # Extend the observation space with goal information
        self.observation_space = spaces.Dict(
            {
                "image": self.observation_space["image"],
                "direction": spaces.Discrete(4),
                "goal": spaces.Discrete(self.num_keys),
                "goal_changed": spaces.Discrete(2),
            }
        )

    # ------------------------------------------------------------------
    # Grid generation
    # ------------------------------------------------------------------

    def _gen_grid(self, width: int, height: int) -> None:
        """Generate the grid with walls and coloured keys."""
        self.grid = Grid(width, height)

        # Outer walls
        self.grid.wall_rect(0, 0, width, height)

        # Place the agent at a random position
        self.place_agent()

        # Place keys
        self.key_positions = {}
        if self._key_positions_config == "random":
            for color in self.goal_colors:
                pos = self.place_obj(Key(color))
                self.key_positions[color] = pos
        else:
            # Fixed positions
            for color, pos in zip(self.goal_colors, self._key_positions_config):
                self.put_obj(Key(color), *pos)
                self.key_positions[color] = tuple(pos)

        # Set initial goal
        self.current_goal = self.goal_colors[0]
        self.mission = f"pick up the {self.current_goal} key"

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[dict, dict]:
        """Reset the environment and the goal-change generator."""
        use_seed = seed if seed is not None else self._seed
        obs, info = super().reset(seed=use_seed, options=options)

        # Create / reset the goal-change generator now that key_positions are set
        rng = np.random.default_rng(use_seed)
        self._goal_generator = GoalChangeGenerator(
            available_goals=self.goal_colors,
            key_positions=self.key_positions,
            rng=rng,
            **self._goal_change_config,
        )
        self._goal_generator.reset(
            initial_goal=self.current_goal, max_steps=self.max_steps
        )

        # Reset tracking
        self.goal_changed_this_step = False
        self.goal_change_event = None
        self.goal_change_history = []
        self.step_count_internal = 0

        # Build extended observation
        obs = self._make_obs(obs)
        info["current_goal"] = self.current_goal
        info["key_positions"] = dict(self.key_positions)
        return obs, info

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, action: int) -> Tuple[dict, float, bool, bool, dict]:
        """Take a step, possibly changing the goal mid-episode."""
        # Execute the primitive action
        obs, reward, terminated, truncated, info = super().step(action)

        # Check for goal change
        self.goal_changed_this_step = False
        self.goal_change_event = None

        if self._goal_generator is not None and not terminated:
            event = self._goal_generator.step(
                current_step=self.step_count,
                agent_pos=tuple(self.agent_pos),
                current_goal=self.current_goal,
            )
            if event is not None:
                self.current_goal = event.new_goal
                self.goal_changed_this_step = True
                self.goal_change_event = event
                self.goal_change_history.append(event)
                self.mission = f"pick up the {self.current_goal} key"

        # Reward: +1 only when agent picks up the key matching current goal.
        # MiniGrid's default step() handles pick_up action and sets
        # self.carrying. We override the reward logic.
        reward = 0.0
        if self.carrying is not None:
            if hasattr(self.carrying, "color") and self.carrying.color == self.current_goal:
                reward = 1.0
                terminated = True
            else:
                # Picked up wrong key — small penalty, not terminal
                reward = -0.1

        # Build extended observation
        obs = self._make_obs(obs)
        info["current_goal"] = self.current_goal
        info["goal_changed"] = self.goal_changed_this_step
        info["goal_change_event"] = self.goal_change_event
        info["key_positions"] = dict(self.key_positions)
        info["agent_pos"] = tuple(self.agent_pos)
        info["agent_dir"] = self.agent_dir

        self.step_count_internal = self.step_count
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _make_obs(self, base_obs: dict) -> dict:
        """Extend the base MiniGrid observation with goal info."""
        goal_idx = self.goal_colors.index(self.current_goal)
        return {
            "image": base_obs["image"],
            "direction": self.agent_dir,
            "goal": goal_idx,
            "goal_changed": int(self.goal_changed_this_step),
        }

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_key_position(self, color: str) -> Optional[Tuple[int, int]]:
        """Get the grid position of a key by colour."""
        return self.key_positions.get(color)

    def get_grid_state(self) -> dict:
        """Get a snapshot of the full grid state for BFS / oracle use."""
        # Build a 2D array: True = walkable, False = wall/blocked
        w, h = self.grid.width, self.grid.height
        walkable = np.ones((w, h), dtype=bool)
        for x in range(w):
            for y in range(h):
                cell = self.grid.get(x, y)
                if cell is not None and isinstance(cell, Wall):
                    walkable[x, y] = False

        return {
            "walkable": walkable,
            "agent_pos": tuple(self.agent_pos),
            "agent_dir": int(self.agent_dir),
            "key_positions": dict(self.key_positions),
            "current_goal": self.current_goal,
            "carrying": self.carrying.color if self.carrying is not None else None,
            "width": w,
            "height": h,
        }
