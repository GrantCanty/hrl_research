"""
Multi-item sequential order fulfillment environment with dynamic mid-episode order changes.

The agent operates in a Four-Rooms grid containing K coloured keys. The agent is assigned
a compound order (e.g. ["red", "blue", "green"]). The mission is completed when all ordered
items have been retrieved. The order can change mid-episode via configurable order-change events.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.world_object import Key, Wall
from minigrid.minigrid_env import MiniGridEnv

from hrl_termination.envs.dynamic_goal_env import GOAL_COLORS, DynamicGoalEnv
from hrl_termination.envs.goal_change_generator import (
    UNREACHABLE,
    ChangeSeverity,
    GoalChangeEvent,
    TriggerMode,
    grid_distance,
    select_by_detour,
)


class MultiItemEnv(DynamicGoalEnv):
    """
    Multi-item sequential order fulfillment environment.

    Parameters
    ----------
    grid_size : int
        Width and height of the grid (default 13).
    num_keys : int
        Total number of keys to spawn in the environment (default 4).
    order_length : int
        Number of items in the initial target order (default 3).
    layout : str
        "four_rooms" or "open" (default "four_rooms").
    max_steps : int
        Maximum steps before timeout (default 250).
    goal_change_config : dict, optional
        Configuration for mid-episode order change events. Recognised keys:
        ``change_step_mode`` ("fixed" | "random" | "progress_conditioned"),
        ``fixed_change_step``, ``change_step_range``, ``severity``,
        ``decoy_duration``, ``progress_threshold`` (fraction of the BFS
        distance to the nearest outstanding item the agent must cover before a
        progress-conditioned change fires, default 0.5),
        ``compatible_max_detour`` (default 2) and ``conflicting_min_detour``
        (default 4), the detour tolerances used to pick the replacement item.
    seed : int, optional
        Random seed.
    """

    def __init__(
        self,
        grid_size: int = 13,
        num_keys: int = 4,
        order_length: int = 3,
        layout: str = "four_rooms",
        max_steps: int = 250,
        goal_change_config: Optional[dict] = None,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(
            grid_size=grid_size,
            num_keys=num_keys,
            layout=layout,
            max_steps=max_steps,
            goal_change_config=None,  # Decouple: parent DynamicGoalEnv must not run single-goal changes
            render_mode=render_mode,
            seed=seed,
            **kwargs,
        )
        self._goal_change_config = None  # Ensure parent generator is never invoked
        self._multi_goal_change_config = goal_change_config
        self.order_length = min(order_length, num_keys)
        self.target_order: List[str] = []
        self.collected_items: List[str] = []
        self.unfulfilled_order: List[str] = []
        self.order_change_history: List[GoalChangeEvent] = []
        self.order_changed_this_step: bool = False
        self.order_change_event: Optional[GoalChangeEvent] = None
        # Colour of a key the agent picked up on the current step that the order
        # does not want; the environment puts such a key straight back down.
        self.last_wrong_pickup: Optional[str] = None
        self._decoy_revert_step: Optional[int] = None
        self._decoy_original_order: Optional[List[str]] = None
        self._goal_change_triggered: bool = False
        self._scheduled_change_step: Optional[int] = None
        # Progress-conditioned triggering state: the item the agent is assumed
        # to pursue (nearest outstanding one at reset) and the BFS distance to
        # it from the reset position.
        self._progress_target: Optional[str] = None
        self._progress_baseline: Optional[int] = None
        self._walkable = None
        self.order_change_skip_reason: Optional[str] = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[dict, dict]:
        obs, info = super().reset(seed=seed, options=options)

        # Generate initial order
        available = list(self.goal_colors)
        if hasattr(self, "np_random") and self.np_random is not None:
            chosen = self.np_random.choice(available, size=self.order_length, replace=False).tolist()
        else:
            chosen = random.sample(available, self.order_length)
        self.target_order = list(chosen)
        self.collected_items = []
        self.unfulfilled_order = list(self.target_order)
        self.order_change_history = []
        self.order_changed_this_step = False
        self.order_change_event = None
        self.last_wrong_pickup = None
        self._decoy_revert_step = None
        self._decoy_original_order = None
        self._goal_change_triggered = False
        self.order_change_skip_reason = None

        # Walls are static for the episode, so one snapshot serves every BFS
        # query made by the trigger and the severity selection.
        self._walkable = super().get_grid_state()["walkable"]
        self._progress_target, self._progress_baseline = self._nearest_outstanding(
            tuple(self.agent_pos)
        )

        # Determine scheduled goal change step if configured
        if self._multi_goal_change_config:
            mode = self._multi_goal_change_config.get("change_step_mode", "fixed")
            if mode == "fixed":
                self._scheduled_change_step = self._multi_goal_change_config.get("fixed_change_step", 35)
            elif mode == "random":
                low, high = self._multi_goal_change_config.get("change_step_range", (10, 60))
                if hasattr(self, "np_random") and self.np_random is not None:
                    self._scheduled_change_step = int(self.np_random.integers(low, high + 1))
                else:
                    self._scheduled_change_step = random.randint(low, high)
            elif mode == "progress_conditioned":
                self._scheduled_change_step = None
            else:
                self._scheduled_change_step = self._multi_goal_change_config.get("fixed_change_step", 35)
        else:
            self._scheduled_change_step = None

        info["target_order"] = list(self.target_order)
        info["unfulfilled_order"] = list(self.unfulfilled_order)
        info["collected_items"] = list(self.collected_items)
        info["scheduled_change_step"] = self._scheduled_change_step
        info["progress_target"] = self._progress_target
        info["progress_baseline"] = self._progress_baseline
        return obs, info

    # ------------------------------------------------------------------
    # Progress-conditioned triggering
    # ------------------------------------------------------------------

    def _nearest_outstanding(
        self, from_pos: Tuple[int, int]
    ) -> Tuple[Optional[str], Optional[int]]:
        """Closest still-required item by BFS, and its distance from ``from_pos``."""
        best_color: Optional[str] = None
        best_dist: Optional[int] = None
        for color in self.unfulfilled_order:
            pos = self.key_positions.get(color)
            if pos is None:
                continue
            dist = grid_distance(from_pos, pos, self._walkable)
            if dist >= UNREACHABLE:
                continue
            if best_dist is None or dist < best_dist:
                best_color, best_dist = color, dist
        return best_color, best_dist

    def _progress_condition_met(self) -> bool:
        """True once the agent has covered enough of the way to its item.

        The environment does not know which item the agent is pursuing, so
        progress is measured against the item that was nearest at reset:
        the change fires when the BFS distance to that item has shrunk by
        ``progress_threshold`` of the reset distance, or when the item is
        collected, whichever comes first.
        """
        if not self.unfulfilled_order:
            return False
        color = self._progress_target
        if color is None:
            # Nothing measurable to make progress on: fire straight away.
            return True
        if color in self.collected_items:
            return True
        baseline = self._progress_baseline
        if baseline is None or baseline <= 0 or baseline >= UNREACHABLE:
            return True
        pos = self.key_positions.get(color)
        if pos is None:
            # The key left the floor (collected), which counts as arrival.
            return True
        remaining = grid_distance(tuple(self.agent_pos), pos, self._walkable)
        if remaining >= UNREACHABLE:
            return False
        threshold = float(
            (self._multi_goal_change_config or {}).get("progress_threshold", 0.5)
        )
        return (1.0 - remaining / baseline) >= threshold

    def progress_fraction(self) -> Optional[float]:
        """Fraction of the reset-time distance to the tracked item covered so far."""
        color = self._progress_target
        baseline = self._progress_baseline
        if color is None or not baseline or baseline >= UNREACHABLE:
            return None
        pos = self.key_positions.get(color)
        if pos is None or color in self.collected_items:
            return 1.0
        remaining = grid_distance(tuple(self.agent_pos), pos, self._walkable)
        if remaining >= UNREACHABLE:
            return None
        return 1.0 - remaining / baseline

    def step(self, action: int) -> Tuple[dict, float, bool, bool, dict]:
        """Execute primitive action and handle multi-item collection and order changes."""
        obs, _, _, truncated, info = super().step(action)
        terminated = False

        self.order_changed_this_step = False
        self.order_change_event = None
        # Cleared every step so a rejected pickup can only be signalled once.
        self.last_wrong_pickup = None

        # Check for decoy reversion
        if self._decoy_revert_step is not None and self.step_count >= self._decoy_revert_step:
            if self._decoy_original_order is not None:
                self.target_order = list(self._decoy_original_order)
                self.unfulfilled_order = [c for c in self.target_order if c not in self.collected_items]
                self.order_changed_this_step = True
            self._decoy_revert_step = None
            self._decoy_original_order = None

        # Check for dynamic order change trigger
        if self._multi_goal_change_config and not terminated and not self._goal_change_triggered:
            mode = self._multi_goal_change_config.get("change_step_mode", "fixed")
            should_trigger = False
            if mode in ("fixed", "random"):
                if self._scheduled_change_step is not None and self.step_count == self._scheduled_change_step:
                    should_trigger = True
            elif mode == "progress_conditioned":
                should_trigger = self._progress_condition_met()
            else:
                change_step = self._multi_goal_change_config.get("fixed_change_step", 35)
                if self.step_count == change_step:
                    should_trigger = True

            if should_trigger and len(self.unfulfilled_order) > 0:
                severity = self._multi_goal_change_config.get("severity", "conflicting")
                available_unused = {
                    c: self.key_positions[c]
                    for c in self.goal_colors
                    if c not in self.target_order and c in self.key_positions
                }
                old_item = self.unfulfilled_order[0] if severity in ("conflicting", "decoy") else self.unfulfilled_order[-1]
                # The replacement is chosen by how far it pulls the agent off
                # its shortest path to the item being replaced: compatible
                # items sit on that path, conflicting ones far from it.
                new_item, detour, skip_reason = select_by_detour(
                    candidates=available_unused,
                    agent_pos=tuple(self.agent_pos),
                    target_pos=self.key_positions.get(old_item),
                    walkable=self._walkable,
                    severity=ChangeSeverity(severity),
                    compatible_max_detour=self._multi_goal_change_config.get(
                        "compatible_max_detour", 2
                    ),
                    conflicting_min_detour=self._multi_goal_change_config.get(
                        "conflicting_min_detour", 4
                    ),
                    rng=self.np_random,
                )
                if new_item is None:
                    # No unused item matched the requested severity, so the
                    # order stays as it is; the reason is reported in info so
                    # experiments can count episodes without a valid change.
                    self.order_change_skip_reason = skip_reason
                else:
                    self._goal_change_triggered = True
                    self.order_change_skip_reason = None

                    if severity == "decoy":
                        self._decoy_original_order = list(self.target_order)
                        self._decoy_revert_step = self.step_count + self._multi_goal_change_config.get("decoy_duration", 10)

                    idx = self.target_order.index(old_item)
                    self.target_order[idx] = new_item
                    self.unfulfilled_order = [c for c in self.target_order if c not in self.collected_items]
                    self.order_changed_this_step = True
                    event = GoalChangeEvent(
                        step=self.step_count,
                        old_goal=old_item,
                        new_goal=new_item,
                        severity=ChangeSeverity(severity),
                        is_decoy=(severity == "decoy"),
                        decoy_revert_step=self._decoy_revert_step,
                        detour=detour,
                    )
                    self.order_change_event = event
                    self.order_change_history.append(event)

        # Multi-item collection logic
        step_reward = -0.01  # small time cost per step
        if self.carrying is not None:
            key_color = self.carrying.color if hasattr(self.carrying, "color") else None
            if key_color in self.unfulfilled_order:
                # Successfully collected an ordered item!
                self.collected_items.append(key_color)
                self.unfulfilled_order.remove(key_color)
                step_reward += 1.0  # +1.0 sub-goal reward
                # Remove key from floor registry & consume it from inventory
                if key_color in self.key_positions:
                    del self.key_positions[key_color]
                self.carrying = None
                if len(self.unfulfilled_order) == 0:
                    # Completed entire order!
                    step_reward += 5.0
                    terminated = True
                else:
                    # ``DynamicGoalEnv.step`` terminates after collecting its
                    # single current goal (red by default).  A multi-item
                    # episode must instead continue until every ordered item
                    # has been collected; otherwise any early red pickup
                    # silently truncates the high-level trajectory.
                    terminated = False
            elif key_color is not None:
                # Collected an item not in order
                step_reward -= 0.1
                # Auto-drop so agent isn't permanently encumbered.  The key goes
                # back onto the cell it was taken from (the one the agent faces),
                # never under the agent: standing on a key makes every
                # action-distance plan unlabellable, because those planners treat
                # key cells as impassable.
                fx, fy = (int(v) for v in self.front_pos)
                if (
                    0 <= fx < self.grid.width
                    and 0 <= fy < self.grid.height
                    and self.grid.get(fx, fy) is None
                ):
                    pos = (fx, fy)
                else:
                    pos = tuple(int(v) for v in self.agent_pos)
                self.put_obj(self.carrying, *pos)
                self.key_positions[key_color] = pos
                self.carrying = None
                self.last_wrong_pickup = key_color

        info["target_order"] = list(self.target_order)
        info["unfulfilled_order"] = list(self.unfulfilled_order)
        info["collected_items"] = list(self.collected_items)
        info["order_changed"] = self.order_changed_this_step
        info["order_change_event"] = self.order_change_event
        info["wrong_pickup"] = self.last_wrong_pickup
        # Set when the trigger fired but no unused item matched the requested
        # severity (e.g. "no_compatible_candidate"), so the order did not change.
        info["goal_change_skipped"] = self.order_change_skip_reason
        info["progress_fraction"] = self.progress_fraction()

        return obs, step_reward, terminated, truncated, info

    def get_grid_state(self) -> dict:
        """Return full environment state dictionary for options and meta-policy."""
        state = super().get_grid_state()
        state.update({
            "target_order": list(self.target_order),
            "unfulfilled_order": list(self.unfulfilled_order),
            "collected_items": list(self.collected_items),
            "wrong_pickup": self.last_wrong_pickup,
        })
        return state
