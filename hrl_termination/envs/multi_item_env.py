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
    action_distance,
    anchored_random_step,
    anchored_step,
    grid_distance,
    select_by_detour,
)

# Change-step modes whose fire step is fixed at reset rather than at fire time.
SCHEDULED_STEP_MODES = ("fixed", "random", "anchored", "anchored_random")
ANCHORED_STEP_MODES = ("anchored", "anchored_random")


class MultiItemEnv(DynamicGoalEnv):
    """
    Multi-item sequential order fulfillment environment.

    Announced vs. rewarded order
    ----------------------------
    ``target_order`` / ``unfulfilled_order`` are what the environment
    *announces*: options, the meta-policy, the detectors and the termination
    strategies all read them. ``true_target_order`` /
    ``true_unfulfilled_order`` are what the environment actually *rewards*.
    Conflicting and compatible changes move both. A decoy is a false
    announcement: it swaps an item in the announced order only, so picking the
    announced decoy item up is rejected exactly like any other unwanted key
    (penalty, key returned to the floor, ``wrong_pickup`` set) and never enters
    ``collected_items``. The episode terminates when the *true* order is empty.

    Matched interventions
    ---------------------
    With ``selection_reference="initial_agent"`` (the default) the whole
    intervention — which item is replaced and what replaces it — is decided at
    reset from seed-determined quantities alone, so two controllers evaluated
    on the same seed face the same task. If the controller has already
    collected the planned item by the time the change fires, the intervention
    is skipped and reported as ``goal_change_skipped ==
    "planned_item_already_collected"`` rather than quietly retargeting.
    ``"current_agent"`` restores the older behaviour, where both choices depend
    on the controller's position and progress at fire time.
    ``progress_conditioned`` timing is trajectory-dependent by construction, so
    even under ``initial_agent`` the *step* at which the planned intervention
    lands still differs between controllers; ``intervention_is_matched`` in
    ``info`` says whether the intervention is fully matched.

    Anchored timing
    ---------------
    A global fixed step is matched but not *exposing*: under matched planning
    the replaced item is the one nearest the start, and a fast controller
    collects it long before a step like 25 arrives, so the intervention is
    skipped for that controller and the episode silently becomes a no-change
    episode.  ``change_step_mode="anchored"`` schedules the fire step per seed
    instead, at ``anchor_fraction`` of ``d0``, the primitive-action distance
    from the reset pose to the planned replaced item.  No controller can collect
    that item in fewer than ``d0`` actions — the optimal action planner is the
    fastest there is — so for any fraction below one the change fires before
    anyone has collected it: in essentially every episode, at the same step,
    with the same items, for every controller on the seed.
    ``anchored_random`` draws the fraction from ``anchor_window`` instead, once
    per seed.

    Parameters
    ----------
    grid_size : int
        Width and height of the grid (default 13).
    num_keys : int
        Total number of keys to spawn in the environment (default 6).
    order_length : int
        Number of items in the initial target order (default 3).
    layout : str
        "four_rooms" or "open" (default "four_rooms").
    key_placement : str
        "uniform" (default) or "rooms"; see :class:`DynamicGoalEnv`.
    max_steps : int
        Maximum steps before timeout (default 250).
    goal_change_config : dict, optional
        Configuration for mid-episode order change events. Recognised keys:
        ``change_step_mode`` ("fixed" | "random" | "progress_conditioned" |
        "anchored" | "anchored_random"),
        ``fixed_change_step``, ``change_step_range``, ``severity``,
        ``decoy_duration``, ``progress_threshold`` (fraction of the BFS
        distance to the nearest outstanding item the agent must cover before a
        progress-conditioned change fires, default 0.5),
        ``anchor_fraction`` (default 0.5) and ``anchor_window`` (default
        ``(0.25, 0.75)``), the fraction of the action distance to the planned
        replaced item at which an anchored change fires,
        ``compatible_max_detour`` (default 2) and ``conflicting_min_detour``
        (default 4), the detour tolerances used to pick the replacement item,
        and ``selection_reference`` ("initial_agent" | "current_agent",
        default "initial_agent").
    seed : int, optional
        Random seed.
    """

    def __init__(
        self,
        grid_size: int = 13,
        num_keys: int = 6,
        order_length: int = 3,
        layout: str = "four_rooms",
        key_placement: str = "uniform",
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
            key_placement=key_placement,
            max_steps=max_steps,
            goal_change_config=None,  # Decouple: parent DynamicGoalEnv must not run single-goal changes
            render_mode=render_mode,
            seed=seed,
            **kwargs,
        )
        self._goal_change_config = None  # Ensure parent generator is never invoked
        self._multi_goal_change_config = goal_change_config
        self.order_length = min(order_length, num_keys)
        # Announced order: what the agent, its options and the detectors see.
        self.target_order: List[str] = []
        self.initial_target_order: List[str] = []
        self.initial_agent_pos: Tuple[int, int] = (0, 0)
        self.initial_agent_dir: int = 0
        self.initial_key_positions: Dict[str, Tuple[int, int]] = {}
        self.unfulfilled_order: List[str] = []
        # Rewarded order: what pickups are accepted against and what decides
        # termination. Equal to the announced order outside a decoy window.
        self.true_target_order: List[str] = []
        self.true_unfulfilled_order: List[str] = []
        self.collected_items: List[str] = []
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
        # Intervention planned at reset (only under selection_reference
        # "initial_agent"); applied verbatim when the trigger fires.
        self.planned_replaced_item: Optional[str] = None
        self.planned_replacement: Optional[str] = None
        self.planned_detour: Optional[int] = None
        self.planned_severity: Optional[str] = None
        self._planned_skip_reason: Optional[str] = None
        self.intervention_is_matched: bool = False
        # Anchored timing: the action distance from the reset pose to the
        # planned replaced item, and the fraction of it the change fires at.
        self.anchor_distance: Optional[int] = None
        self.anchor_fraction_used: Optional[float] = None
        self.anchor_fallback: bool = False

    @property
    def selection_reference(self) -> str:
        """Which agent position the intervention is decided from."""
        reference = (self._multi_goal_change_config or {}).get(
            "selection_reference", "initial_agent"
        )
        if reference not in {"initial_agent", "current_agent"}:
            raise ValueError(
                "selection_reference must be 'initial_agent' or 'current_agent'"
            )
        return reference

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[dict, dict]:
        obs, info = super().reset(seed=seed, options=options)

        # Generate initial order
        available = list(self.goal_colors)
        if hasattr(self, "np_random") and self.np_random is not None:
            chosen = self.np_random.choice(available, size=self.order_length, replace=False).tolist()
        else:
            chosen = random.sample(available, self.order_length)
        self.target_order = list(chosen)
        self.initial_target_order = list(chosen)
        self.initial_agent_pos = tuple(int(v) for v in self.agent_pos)
        self.initial_agent_dir = int(self.agent_dir)
        self.initial_key_positions = {
            color: (int(pos[0]), int(pos[1]))
            for color, pos in self.key_positions.items()
        }
        self.collected_items = []
        self.unfulfilled_order = list(self.target_order)
        self.true_target_order = list(self.target_order)
        self.true_unfulfilled_order = list(self.target_order)
        self.order_change_history = []
        self.order_changed_this_step = False
        self.order_change_event = None
        self.last_wrong_pickup = None
        self._decoy_revert_step = None
        self._decoy_original_order = None
        self._goal_change_triggered = False
        self.order_change_skip_reason = None
        self.planned_replaced_item = None
        self.planned_replacement = None
        self.planned_detour = None
        self.planned_severity = None
        self._planned_skip_reason = None
        self.intervention_is_matched = False
        self.anchor_distance = None
        self.anchor_fraction_used = None
        self.anchor_fallback = False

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
            elif mode in ("progress_conditioned",) + ANCHORED_STEP_MODES:
                # Anchored timing needs the planned replaced item, which is
                # decided just below; progress timing has no scheduled step.
                self._scheduled_change_step = None
            else:
                self._scheduled_change_step = self._multi_goal_change_config.get("fixed_change_step", 35)
        else:
            self._scheduled_change_step = None

        if self._multi_goal_change_config and self.selection_reference == "initial_agent":
            self._plan_intervention(tuple(self.agent_pos))
            mode = self._multi_goal_change_config.get("change_step_mode", "fixed")
            self.intervention_is_matched = mode in SCHEDULED_STEP_MODES

        if (
            self._multi_goal_change_config
            and self._multi_goal_change_config.get("change_step_mode", "fixed")
            in ANCHORED_STEP_MODES
        ):
            self._schedule_anchored_change()

        info["target_order"] = list(self.target_order)
        info["unfulfilled_order"] = list(self.unfulfilled_order)
        info["true_target_order"] = list(self.true_target_order)
        info["true_unfulfilled_order"] = list(self.true_unfulfilled_order)
        info["collected_items"] = list(self.collected_items)
        info["progress_target"] = self._progress_target
        info["progress_baseline"] = self._progress_baseline
        info.update(self._planned_intervention_info())
        return obs, info

    # ------------------------------------------------------------------
    # Matched intervention planning
    # ------------------------------------------------------------------

    def _planned_intervention_info(self) -> dict:
        return {
            "planned_replaced_item": self.planned_replaced_item,
            "planned_replacement": self.planned_replacement,
            "planned_detour": self.planned_detour,
            "planned_severity": self.planned_severity,
            "intervention_is_matched": self.intervention_is_matched,
            "scheduled_change_step": self._scheduled_change_step,
            "anchor_distance": self.anchor_distance,
            "anchor_fraction_used": self.anchor_fraction_used,
            "anchor_fallback": self.anchor_fallback,
            "change_step_mode": (
                (self._multi_goal_change_config or {}).get("change_step_mode", "fixed")
                if self._multi_goal_change_config else None
            ),
            "selection_reference": (
                self.selection_reference if self._multi_goal_change_config else None
            ),
        }

    def intervention_manifest(self) -> dict:
        """Immutable, JSON-safe description of this episode's intervention.

        The manifest records every reset-time random outcome that determines
        the matched task.  Controllers may execute different trajectories, but
        equal seeds under ``selection_reference='initial_agent'`` must produce
        equal manifests.
        """
        config = dict(self._multi_goal_change_config or {})
        return {
            "schema_version": 1,
            "grid_size": int(self.width),
            "layout": self.layout,
            "key_placement": self.key_placement,
            "agent_start_pos": list(self.initial_agent_pos),
            "agent_start_dir": self.initial_agent_dir,
            "key_positions": {
                color: [int(pos[0]), int(pos[1])]
                for color, pos in sorted(self.initial_key_positions.items())
            },
            "initial_target_order": list(self.initial_target_order),
            "trigger": {
                "mode": config.get("change_step_mode", "fixed") if config else None,
                "scheduled_step": self._scheduled_change_step,
                "range": list(config.get("change_step_range", (10, 60))) if config else None,
                "anchor_fraction": self.anchor_fraction_used,
                "anchor_distance": self.anchor_distance,
                "anchor_fallback": self.anchor_fallback,
                "selection_reference": self.selection_reference if config else None,
            },
            "intervention": {
                "severity": self.planned_severity,
                "replaced_item": self.planned_replaced_item,
                "replacement": self.planned_replacement,
                "detour": self.planned_detour,
                "decoy_duration": config.get("decoy_duration") if config else None,
                "planning_skip_reason": self._planned_skip_reason,
                "matched": self.intervention_is_matched,
            },
        }

    def _anchor_item(self) -> Optional[str]:
        """Item whose action distance anchors the fire step.

        The planned replaced item under matched planning; otherwise the item a
        controller would plausibly reach first, so the anchor still bounds how
        soon the order can start emptying.
        """
        if self.planned_replaced_item is not None:
            return self.planned_replaced_item
        return self._progress_target

    def _schedule_anchored_change(self) -> None:
        """Fix the anchored fire step at reset from the anchor distance.

        ``d0`` is measured in primitive actions from the reset pose, with the
        keys treated as obstacles, exactly as every action-distance planner in
        the codebase measures them.  A fraction below one therefore fires while
        the anchor item is provably still on the floor.  An unreachable or
        missing anchor falls back to ``fixed_change_step`` and sets
        ``anchor_fallback``.
        """
        config = self._multi_goal_change_config or {}
        mode = config.get("change_step_mode", "anchored")
        anchor = self._anchor_item()
        blocked = tuple(
            (int(p[0]), int(p[1])) for p in self.key_positions.values()
        )
        distance = action_distance(
            tuple(int(v) for v in self.agent_pos),
            int(self.agent_dir),
            self.key_positions.get(anchor) if anchor is not None else None,
            self._walkable,
            blocked,
        )
        self.anchor_distance = None if distance >= UNREACHABLE else int(distance)

        if mode == "anchored":
            fraction = float(config.get("anchor_fraction", 0.5))
            scheduled = anchored_step(self.anchor_distance, fraction)
            self.anchor_fraction_used = fraction
        else:
            window = tuple(config.get("anchor_window", (0.25, 0.75)))
            scheduled = anchored_random_step(
                self.anchor_distance, window, self.np_random
            )
            self.anchor_fraction_used = (
                None if not self.anchor_distance
                else scheduled / self.anchor_distance
            )

        if scheduled is None:
            self.anchor_fallback = True
            self.anchor_fraction_used = None
            self._scheduled_change_step = config.get("fixed_change_step", 35)
        else:
            self._scheduled_change_step = scheduled

    def _plan_intervention(self, initial_agent_pos: Tuple[int, int]) -> None:
        """Fix the whole intervention at reset from seed-determined quantities.

        The replaced item is the one a sensible controller would go for first
        (nearest to the reset position) for conflicting and decoy severities,
        and the one it would leave for last (farthest) for compatible ones.
        The replacement is then chosen by the usual detour criteria measured
        from the reset position, so neither choice depends on the controller.
        """
        config = self._multi_goal_change_config or {}
        severity = config.get("severity", "conflicting")
        self.planned_severity = severity

        farthest = severity == "compatible"
        replaced = self._extreme_order_item(initial_agent_pos, farthest=farthest)
        if replaced is None:
            self._planned_skip_reason = "no_reachable_order_item"
            return
        self.planned_replaced_item = replaced

        candidates = {
            c: self.key_positions[c]
            for c in self.goal_colors
            if c not in self.target_order and c in self.key_positions
        }
        replacement, detour, skip_reason = select_by_detour(
            candidates=candidates,
            agent_pos=initial_agent_pos,
            target_pos=self.key_positions.get(replaced),
            walkable=self._walkable,
            severity=ChangeSeverity(severity),
            compatible_max_detour=config.get("compatible_max_detour", 2),
            conflicting_min_detour=config.get("conflicting_min_detour", 4),
            rng=self.np_random,
        )
        self.planned_replacement = replacement
        self.planned_detour = detour
        self._planned_skip_reason = skip_reason

    def _extreme_order_item(
        self, from_pos: Tuple[int, int], farthest: bool
    ) -> Optional[str]:
        """Nearest (or farthest) still-ordered item from ``from_pos`` by BFS."""
        best_color: Optional[str] = None
        best_dist: Optional[int] = None
        for color in self.target_order:
            pos = self.key_positions.get(color)
            if pos is None:
                continue
            dist = grid_distance(from_pos, pos, self._walkable)
            if dist >= UNREACHABLE:
                continue
            if best_dist is None or (dist > best_dist if farthest else dist < best_dist):
                best_color, best_dist = color, dist
        return best_color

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
        if not self.true_unfulfilled_order:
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

    def _revert_decoy(self) -> None:
        """End a decoy window: the announcement returns to the rewarded order."""
        self.target_order = list(self.true_target_order)
        self.unfulfilled_order = [
            c for c in self.target_order if c not in self.collected_items
        ]
        self.order_changed_this_step = True
        self._decoy_revert_step = None
        self._decoy_original_order = None

    def step(self, action: int) -> Tuple[dict, float, bool, bool, dict]:
        """Execute primitive action and handle multi-item collection and order changes."""
        obs, _, _, truncated, info = super().step(action)
        terminated = False

        self.order_changed_this_step = False
        self.order_change_event = None
        # Cleared every step so a rejected pickup can only be signalled once.
        self.last_wrong_pickup = None

        # Check for decoy reversion: the announcement returns to the order that
        # has been the rewarded one all along.
        if self._decoy_revert_step is not None and self.step_count >= self._decoy_revert_step:
            self._revert_decoy()

        # Check for dynamic order change trigger
        if self._multi_goal_change_config and not self._goal_change_triggered:
            mode = self._multi_goal_change_config.get("change_step_mode", "fixed")
            should_trigger = False
            if mode in SCHEDULED_STEP_MODES:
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
                if self.selection_reference == "initial_agent":
                    old_item = self.planned_replaced_item
                    new_item = self.planned_replacement
                    detour = self.planned_detour
                    skip_reason = self._planned_skip_reason
                    if (
                        new_item is not None
                        and old_item is not None
                        and old_item in self.collected_items
                    ):
                        # The planned item is gone for this controller. Keeping
                        # the task identical matters more than firing, so the
                        # intervention is dropped and the difference in exposure
                        # is reported instead of being papered over. A seed with
                        # no valid plan at all keeps its planning reason, which
                        # is the same for every controller.
                        new_item = None
                        skip_reason = "planned_item_already_collected"
                    if new_item is None:
                        self._goal_change_triggered = True
                else:
                    available_unused = {
                        c: self.key_positions[c]
                        for c in self.goal_colors
                        if c not in self.target_order and c in self.key_positions
                    }
                    old_item = (
                        self.unfulfilled_order[0]
                        if severity in ("conflicting", "decoy")
                        else self.unfulfilled_order[-1]
                    )
                    # The replacement is chosen by how far it pulls the agent
                    # off its shortest path to the item being replaced:
                    # compatible items sit on that path, conflicting ones far
                    # from it.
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

                    announced_only = severity == "decoy"
                    if announced_only:
                        self._decoy_original_order = list(self.target_order)
                        self._decoy_revert_step = self.step_count + self._multi_goal_change_config.get("decoy_duration", 10)

                    idx = self.target_order.index(old_item)
                    self.target_order[idx] = new_item
                    self.unfulfilled_order = [c for c in self.target_order if c not in self.collected_items]
                    if not announced_only:
                        true_idx = self.true_target_order.index(old_item)
                        self.true_target_order[true_idx] = new_item
                        self.true_unfulfilled_order = [
                            c for c in self.true_target_order
                            if c not in self.collected_items
                        ]
                    self.order_changed_this_step = True
                    event = GoalChangeEvent(
                        step=self.step_count,
                        old_goal=old_item,
                        new_goal=new_item,
                        severity=ChangeSeverity(severity),
                        is_decoy=announced_only,
                        decoy_revert_step=self._decoy_revert_step,
                        detour=detour,
                        announced_only=announced_only,
                    )
                    self.order_change_event = event
                    self.order_change_history.append(event)

        # Multi-item collection logic
        step_reward = -0.01  # small time cost per step
        if self.carrying is not None:
            key_color = self.carrying.color if hasattr(self.carrying, "color") else None
            # Acceptance is judged against the *rewarded* order, so an item
            # announced only by a decoy is refused like any other wrong key.
            if key_color in self.true_unfulfilled_order:
                # Successfully collected an ordered item!
                self.collected_items.append(key_color)
                self.true_unfulfilled_order.remove(key_color)
                self.unfulfilled_order = [
                    c for c in self.target_order if c not in self.collected_items
                ]
                step_reward += 1.0  # +1.0 sub-goal reward
                # Remove key from floor registry & consume it from inventory
                if key_color in self.key_positions:
                    del self.key_positions[key_color]
                self.carrying = None
                if len(self.true_unfulfilled_order) == 0:
                    # Completed entire order!
                    step_reward += 5.0
                    terminated = True
                    # The episode is over, so an outstanding decoy announcement
                    # has nothing left to mislead: settle it before reporting.
                    if self._decoy_revert_step is not None:
                        self._revert_decoy()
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
        info["true_target_order"] = list(self.true_target_order)
        info["true_unfulfilled_order"] = list(self.true_unfulfilled_order)
        info["collected_items"] = list(self.collected_items)
        info["order_changed"] = self.order_changed_this_step
        info.update(self._planned_intervention_info())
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
            # Announced order: the contract options, the meta-policy, the
            # detectors and the termination strategies already rely on.
            "target_order": list(self.target_order),
            "unfulfilled_order": list(self.unfulfilled_order),
            # Rewarded order: what pickups are accepted against.
            "true_target_order": list(self.true_target_order),
            "true_unfulfilled_order": list(self.true_unfulfilled_order),
            "collected_items": list(self.collected_items),
            "wrong_pickup": self.last_wrong_pickup,
            "planned_replaced_item": self.planned_replaced_item,
            "planned_replacement": self.planned_replacement,
            "planned_detour": self.planned_detour,
            "planned_severity": self.planned_severity,
            "intervention_is_matched": self.intervention_is_matched,
            "scheduled_change_step": self._scheduled_change_step,
            "anchor_distance": self.anchor_distance,
            "anchor_fraction_used": self.anchor_fraction_used,
            "anchor_fallback": self.anchor_fallback,
        })
        return state
