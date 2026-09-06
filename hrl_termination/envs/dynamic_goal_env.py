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

    Announced vs. rewarded objective
    --------------------------------
    ``current_goal`` is what the environment *announces*: it drives the
    observation, the mission string, the mismatch detectors and the
    termination strategies. ``true_goal`` is the objective the environment
    actually *rewards*. Conflicting and compatible changes move both. A decoy
    is a false announcement: it moves ``current_goal`` only, so picking up the
    announced decoy key earns the ordinary wrong-key penalty and does not end
    the episode, while picking up ``true_goal`` is rewarded throughout. On the
    decoy's revert the two coincide again.

    Parameters
    ----------
    grid_size : int
        Width and height of the square grid (default 8). The ``four_rooms``
        layout requires at least 9 cells per side.
    layout : str
        ``"open"`` for the original empty room or ``"four_rooms"`` for four
        rooms joined by narrow doorways. With random key placement, the latter
        places one key in each room (up to four keys).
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
        layout: str = "four_rooms",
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
        if layout not in {"open", "four_rooms"}:
            raise ValueError("layout must be 'open' or 'four_rooms'")
        if layout == "four_rooms" and grid_size < 9:
            raise ValueError("four_rooms layout requires grid_size >= 9")
        self.layout = layout
        self.goal_colors = GOAL_COLORS[:num_keys]
        self._goal_change_config = goal_change_config or {}
        self._seed = seed

        # Will be set during _gen_grid
        self.key_positions: Dict[str, Tuple[int, int]] = {}
        self.goal_rooms: Dict[str, Optional[str]] = {}
        self.room_bounds: Dict[str, Tuple[int, int, int, int]] = {}
        self._announced_goal: str = ""
        self.true_goal: str = ""
        self.goal_changed_this_step: bool = False
        self.goal_change_event: Optional[GoalChangeEvent] = None
        self.goal_change_history: List[GoalChangeEvent] = []
        self.goal_change_skip_reason: Optional[str] = None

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
    # Announced vs. rewarded objective
    # ------------------------------------------------------------------

    @property
    def current_goal(self) -> str:
        """The announced objective: what observations and strategies see."""
        return self._announced_goal

    @current_goal.setter
    def current_goal(self, value: str) -> None:
        """Set the objective outright.

        Assigning ``current_goal`` moves the rewarded objective as well, so
        callers that retarget the environment directly (navigation training and
        evaluation) keep working. Only a decoy announcement writes
        ``_announced_goal`` on its own, leaving ``true_goal`` untouched.
        """
        self._announced_goal = value
        self.true_goal = value

    # ------------------------------------------------------------------
    # Grid generation
    # ------------------------------------------------------------------

    def _gen_grid(self, width: int, height: int) -> None:
        """Generate the grid with walls and coloured keys."""
        self.grid = Grid(width, height)

        # Outer walls and, optionally, the internal FourRooms walls.
        self.grid.wall_rect(0, 0, width, height)
        if self.layout == "four_rooms":
            self._build_four_rooms(width, height)

        # Place the agent at a random position
        self.place_agent()

        # Place keys
        self.key_positions = {}
        self.goal_rooms = {}
        if self._key_positions_config == "random":
            for index, color in enumerate(self.goal_colors):
                room = self._room_names()[index] if self.layout == "four_rooms" else None
                pos = self._place_key(color, room)
                self.key_positions[color] = pos
                self.goal_rooms[color] = room
        else:
            # Fixed positions
            for color, pos in zip(self.goal_colors, self._key_positions_config):
                self.put_obj(Key(color), *pos)
                self.key_positions[color] = tuple(pos)
                self.goal_rooms[color] = self.room_for_position(tuple(pos))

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

        # A caller may choose the initial external objective for balanced
        # goal-conditioned training. The standard experiment runner leaves
        # this unset, preserving the original red-first protocol.
        initial_goal = (options or {}).get("initial_goal")
        if initial_goal is not None:
            if initial_goal not in self.goal_colors:
                raise ValueError(f"Unknown initial_goal: {initial_goal}")
            self.current_goal = initial_goal
            self.mission = f"pick up the {self.current_goal} key"

        # Create / reset the goal-change generator now that key_positions are set
        if self._goal_change_config:
            rng = np.random.default_rng(use_seed)
            self._goal_generator = GoalChangeGenerator(
                available_goals=self.goal_colors,
                key_positions=self.key_positions,
                rng=rng,
                **self._goal_change_config,
            )
            self._goal_generator.reset(
                initial_goal=self.current_goal,
                max_steps=self.max_steps,
                initial_agent_pos=tuple(self.agent_pos),
                walkable=self.get_grid_state()["walkable"],
                initial_agent_dir=int(self.agent_dir),
            )
        else:
            self._goal_generator = None

        # Reset tracking
        self.goal_changed_this_step = False
        self.goal_change_event = None
        self.goal_change_history = []
        self.goal_change_skip_reason = None
        self.step_count_internal = 0

        # Build extended observation
        obs = self._make_obs(obs)
        info["current_goal"] = self.current_goal
        info["announced_goal"] = self.current_goal
        info["true_goal"] = self.true_goal
        info["key_positions"] = dict(self.key_positions)
        info["goal_rooms"] = dict(self.goal_rooms)
        info.update(self.goal_change_schedule())
        return obs, info

    def goal_change_schedule(self) -> dict:
        """This episode's change schedule, as far as it is fixed at reset."""
        if self._goal_generator is None:
            return {"scheduled_change_step": None}
        return self._goal_generator.schedule_info()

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
        self.goal_change_skip_reason = None

        # A change (or a decoy revert) landing on the very step the agent picks
        # up the goal key would retroactively invalidate a completed objective,
        # so the generator is not consulted once the goal has been reached.
        goal_reached = (
            self.carrying is not None
            and getattr(self.carrying, "color", None) == self.true_goal
        )

        if self._goal_generator is not None and not terminated and not goal_reached:
            event = self._goal_generator.step(
                current_step=self.step_count,
                agent_pos=tuple(self.agent_pos),
                current_goal=self.current_goal,
            )
            if event is not None:
                if event.announced_only:
                    # Decoy: only the announcement moves.
                    self._announced_goal = event.new_goal
                else:
                    self.current_goal = event.new_goal
                self.goal_changed_this_step = True
                self.goal_change_event = event
                self.goal_change_history.append(event)
                self.mission = f"pick up the {self.current_goal} key"
            self.goal_change_skip_reason = self._goal_generator.last_skip_reason

        # Reward: +1 only when the agent carries the key matching the *true*
        # goal.  MiniGrid's default step() handles pick_up and sets
        # self.carrying; we override the reward logic.  A decoy only changes
        # the announcement, so the announced decoy key counts as a wrong key.
        reward = 0.0
        if self.carrying is not None:
            if hasattr(self.carrying, "color") and self.carrying.color == self.true_goal:
                reward = 1.0
                terminated = True
            else:
                # Picked up wrong key — small penalty, not terminal
                reward = -0.1

        # Build extended observation
        obs = self._make_obs(obs)
        info["current_goal"] = self.current_goal
        info["announced_goal"] = self.current_goal
        info["true_goal"] = self.true_goal
        info["goal_changed"] = self.goal_changed_this_step
        info["goal_change_event"] = self.goal_change_event
        # Reason the most recent trigger attempt produced no change (e.g.
        # "no_compatible_candidate"), or None if the last attempt succeeded or
        # the trigger has not fired yet.
        info["goal_change_skipped"] = self.goal_change_skip_reason
        info["key_positions"] = dict(self.key_positions)
        info["goal_rooms"] = dict(self.goal_rooms)
        info["agent_room"] = self.room_for_position(tuple(self.agent_pos))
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

    def _build_four_rooms(self, width: int, height: int) -> None:
        """Split the grid into four connected rooms with one doorway per side.

        The doorways are empty cells rather than interactive MiniGrid doors.
        This keeps the first multi-room benchmark focused on navigation and
        objective-aware interruption; locked-door skills can be added later.
        """
        mid_x, mid_y = width // 2, height // 2
        upper_door_y, lower_door_y = mid_y // 2, mid_y + (height - 1 - mid_y) // 2
        left_door_x, right_door_x = mid_x // 2, mid_x + (width - 1 - mid_x) // 2

        for y in range(1, height - 1):
            if y not in {upper_door_y, lower_door_y}:
                self.put_obj(Wall(), mid_x, y)
        for x in range(1, width - 1):
            if x not in {left_door_x, right_door_x}:
                self.put_obj(Wall(), x, mid_y)

        self.room_bounds = {
            "top_left": (1, mid_x - 1, 1, mid_y - 1),
            "top_right": (mid_x + 1, width - 2, 1, mid_y - 1),
            "bottom_left": (1, mid_x - 1, mid_y + 1, height - 2),
            "bottom_right": (mid_x + 1, width - 2, mid_y + 1, height - 2),
        }

    def _room_names(self) -> List[str]:
        return ["top_left", "top_right", "bottom_left", "bottom_right"]

    def _place_key(self, color: str, room: Optional[str]) -> Tuple[int, int]:
        """Place a key in a designated room, never on the agent's cell."""
        if room is None:
            candidates = [
                (x, y) for x in range(1, self.grid.width - 1)
                for y in range(1, self.grid.height - 1)
                if self.grid.get(x, y) is None and (x, y) != tuple(self.agent_pos)
            ]
        else:
            min_x, max_x, min_y, max_y = self.room_bounds[room]
            candidates = [
                (x, y) for x in range(min_x, max_x + 1)
                for y in range(min_y, max_y + 1)
                if self.grid.get(x, y) is None and (x, y) != tuple(self.agent_pos)
            ]
        if not candidates:
            raise RuntimeError(f"No free cell available for {color} key in {room}")
        pos = candidates[self._rand_int(0, len(candidates))]
        self.put_obj(Key(color), *pos)
        return pos

    def room_for_position(self, pos: Tuple[int, int]) -> Optional[str]:
        """Return the room containing ``pos``; doorways return ``None``."""
        for room, (min_x, max_x, min_y, max_y) in self.room_bounds.items():
            if min_x <= pos[0] <= max_x and min_y <= pos[1] <= max_y:
                return room
        return None

    def get_key_position(self, color: str) -> Optional[Tuple[int, int]]:
        """Get the grid position of a key by colour."""
        return self.key_positions.get(color)

    def get_grid_state(self) -> dict:
        """Get a snapshot of the full grid state for BFS / oracle use."""
        # Build a 2D array: True = walkable, False = wall/blocked.  Keep a
        # separate live key map as well: ``key_positions`` records original
        # placements for goal-change bookkeeping, whereas a key may later be
        # picked up or dropped during an episode.
        w, h = self.grid.width, self.grid.height
        walkable = np.ones((w, h), dtype=bool)
        key_cells: Dict[str, Tuple[int, int]] = {}
        for x in range(w):
            for y in range(h):
                cell = self.grid.get(x, y)
                if cell is not None and isinstance(cell, Wall):
                    walkable[x, y] = False
                elif cell is not None and isinstance(cell, Key):
                    key_cells[cell.color] = (x, y)

        return {
            "walkable": walkable,
            "agent_pos": tuple(self.agent_pos),
            "agent_dir": int(self.agent_dir),
            "key_positions": dict(self.key_positions),
            "key_cells": key_cells,
            "goal_rooms": dict(self.goal_rooms),
            "agent_room": self.room_for_position(tuple(self.agent_pos)),
            "layout": self.layout,
            # ``current_goal`` stays the announced goal so options, detectors
            # and termination strategies keep their existing contract.
            "current_goal": self.current_goal,
            "announced_goal": self.current_goal,
            "true_goal": self.true_goal,
            "carrying": self.carrying.color if self.carrying is not None else None,
            "width": w,
            "height": h,
        }
