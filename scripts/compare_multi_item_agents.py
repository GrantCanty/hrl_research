#!/usr/bin/env python3
"""
Master Comparison Benchmark: Reactive Navigation vs HRL Termination Strategies
on Multi-Item Sequential Order Fulfillment.

Features:
- Paired episode seeds across all agents
- Flexible goal change timing (fixed step, uniform random interval, progress-conditioned)
- Comprehensive distributional diagnostics: Mean ± Std, Median (P50), P95, P99, Timeout Rate
- Deliberation cost sensitivity evaluation (zeta in [0, 5])
- Chattering and switching dynamics
- Optional watchdog timeout ablation for learned termination
- Optional exact action-oracle ceiling baseline (--include_bfs), with per-episode
  signed regret
- Detection (Student 1) vs decision (Student 2) false-positive accounting, plus
  detector ROC/PR curves over the tau grid, at step and change-event level
- Wasted steps: primitive steps spent on an obsolete option after the change

False-positive ground truth
---------------------------
Positives are change EVENTS that actually invalidated the option that was
running when they fired, not events the generator happened to call
"conflicting".  Severity is defined against a list position
(``unfulfilled_order[0]`` for conflicting/decoy, ``[-1]`` for compatible) while
the meta-policy pursues whichever colour it likes, so a conflicting change can
leave the option perfectly valid and a compatible one can remove the pursued
item.  A decoy changes only the announced objective, so it never invalidates.
The severity-name view is reported alongside under ``*_by_severity``.

Detectors and strategies
------------------------
``--mismatch_type`` takes a *list* of detectors.  The signal-consuming
strategies (``mismatch_threshold_<detector>_<tau>``) are instantiated once per
(detector, tau) pair, so one run covers the whole detector x tau grid.  The
strategies that ignore M (fixed_duration, goal_reached, immediate, value_based,
delib_cost_*) run once, and ``learned`` / ``learned_watchdog`` are pinned to the
goal-identity signal they were trained on.  All four detectors are still scored
at every step for the detection diagnostics regardless of the list.

Objective semantics
-------------------
``MultiItemEnv``'s order is an **unordered set**: picking up *any* colour in
``unfulfilled_order`` fulfils part of the order.  The "current external goal"
handed to the termination strategies is therefore the option's own target when
that target is still outstanding, and otherwise the nearest outstanding item.
Treating ``unfulfilled_order[0]`` as the goal (as this script previously did)
made ``immediate`` / ``value_based`` / ``deliberation_cost`` see target != goal
on every step whenever the meta-policy legitimately picked a different
outstanding item, inflating their switch counts.

Switching frequency here counts **strategy-triggered** terminations only:
natural option completion breaks out of the inner loop before the strategy is
consulted, so it is never counted as a switch.

Usage:
    python scripts/compare_multi_item_agents.py \
      --dqn_checkpoint checkpoints/primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt \
      --meta_checkpoint checkpoints/meta_policy/meta_policy_dqn.best.pt \
      --learned_checkpoint checkpoints/learned_termination/learned_termination_last_meta.best.pt \
      --num_episodes 500 \
      --change_severity conflicting \
      --goal_change_mode random \
      --goal_change_range 10 60 \
      --mismatch_type goal_identity geometric value_based predictive \
      --mismatch_thresholds 0.3 0.5 0.7 \
      --include_bfs \
      --output_dir results/multi_item_benchmark/conflicting
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple, Optional
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.agents.goal_conditioned_dqn import (
    GoalConditionedDQN,
    checkpoint_goal_colors,
)
from hrl_termination.agents.shaping import ActionDistanceOracle
from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS
from hrl_termination.envs.multi_item_env import MultiItemEnv
from hrl_termination.logging.roc import (
    AUPRC_DEFINITION,
    aggregate_event_scores,
    compute_detector_curves,
    curves_to_dict,
    option_invalidation_flags,
    summarize_auc,
)
from hrl_termination.logging.provenance import build_run_provenance
from hrl_termination.mismatch.geometric import GeometricMismatch
from hrl_termination.mismatch.goal_identity import GoalIdentityMismatch
from hrl_termination.mismatch.multi_item import (
    UNREACHABLE,
    key_obstacles,
    nearest_item,
    nearest_item_actions,
)
from hrl_termination.mismatch.predictive import PredictiveMismatch
from hrl_termination.mismatch.value_based import ValueBasedMismatch
from hrl_termination.mismatch.cusum import CUSUMChangeDetector
from hrl_termination.mismatch.successor_cosine import SuccessorFeatureCosineDetector
from hrl_termination.oracle.multi_item_oracle import (
    item_in_front,
    plan_collect_all,
    plan_collect_all_with_release,
)
from hrl_termination.options.meta_policy import SMDPMetaPolicyDQN
from hrl_termination.options.rl_navigate_to import RLNavigateToOption
from hrl_termination.termination.fixed_duration import FixedDurationTermination
from hrl_termination.termination.goal_reached import GoalReachedTermination
from hrl_termination.termination.immediate import ImmediateTermination
from hrl_termination.termination.mismatch_threshold import MismatchThresholdTermination
from hrl_termination.termination.value_based import ValueBasedTermination
from hrl_termination.termination.deliberation_cost import DeliberationCostTermination
from hrl_termination.termination.learned import LearnedTermination
from hrl_termination.termination.option_critic import OptionCriticTermination
from hrl_termination.termination.trio import TRIOTermination


DETECTOR_CLASSES = {
    "goal_identity": GoalIdentityMismatch,
    "geometric": GeometricMismatch,
    "value_based": ValueBasedMismatch,
    "predictive": PredictiveMismatch,
    "cusum": CUSUMChangeDetector,
    "successor_cosine": SuccessorFeatureCosineDetector,
}


SIGNAL_FREE_STRATEGY_DETECTOR = "goal_identity"
LEARNED_STRATEGY_DETECTOR = "goal_identity"

# MiniGrid's ``done`` action is a no-op; the oracle uses it to stand still.
WAIT_ACTION = 6
PICKUP_ACTION = 3

# Canonical results key for the ceiling baseline, and the legacy name the
# scientific sweep and the plotting script still read.  Both are written.
ORACLE_KEY = "oracle_exact"
ORACLE_ALIAS_KEY = "oracle_bfs"


def make_detectors() -> Dict[str, object]:
    """Instantiate all four mismatch detectors (they are stateless)."""
    return {name: cls() for name, cls in DETECTOR_CLASSES.items()}


# A table column is (header, width, formatter).  ``format_row`` renders the
# header line and every data row through the same list, so widths live in one
# place and a ``None`` value always prints as 'N/A'.
Column = Tuple[str, int, Callable[[Any], str]]


def format_row(columns: Sequence[Column], values: Optional[Sequence[Any]] = None) -> str:
    """Render one table line. ``values=None`` renders the header line."""
    cells: List[str] = []
    for idx, (header, width, formatter) in enumerate(columns):
        if values is None:
            text = header
        else:
            value = values[idx]
            text = "N/A" if value is None else formatter(value)
        cells.append(f"{text:<{width}}")
    return " | ".join(cells).rstrip()


def normalize_auc(auc_summary: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Blank out AUROC/AUPRC for detectors whose steps carry only one class.

    A condition that runs a single severity has either no positives (compatible,
    decoy) or no negatives (conflicting); the area under the resulting curve is
    undefined rather than zero.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for name, entry in (auc_summary or {}).items():
        item = dict(entry)
        if not entry.get("num_positive") or not entry.get("num_negative"):
            item["auroc"] = None
            item["auprc"] = None
            item["auroc_rank"] = None
            item["average_precision"] = None
            item["auroc_ci"] = None
        out[name] = item
    return out


def current_external_goal(state: dict, chosen_color: str) -> str:
    """Resolve the set-valued order into a single goal colour for beta(s, o, g).

    The order is unordered, so the option's own target is "the goal" whenever it
    is still outstanding; otherwise the objective is represented by the nearest
    outstanding item (BFS from the agent).  Falls back to the option's target
    when nothing outstanding is reachable.
    """
    unfulfilled = state.get("unfulfilled_order", [])
    if not unfulfilled:
        return chosen_color
    if chosen_color in unfulfilled:
        return chosen_color
    nearest, dist = nearest_item(
        state.get("agent_pos"), unfulfilled, state.get("key_positions", {}),
        state["walkable"],
    )
    if nearest is None or dist >= UNREACHABLE:
        return chosen_color
    return nearest


def bootstrap_mean_ci(
    data: List[float], num_bootstraps: int = 1000, ci: float = 0.95, seed: int = 42
) -> Dict[str, float]:
    """Non-parametric bootstrap CI for the mean."""
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
    rng = np.random.default_rng(seed)
    boot = rng.choice(arr, size=(num_bootstraps, arr.size), replace=True).mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": float(arr.mean()),
        "ci_lower": float(np.percentile(boot, alpha * 100)),
        "ci_upper": float(np.percentile(boot, (1.0 - alpha) * 100)),
    }


def _record_regret(
    stats: dict,
    series: dict,
    oracle_steps: Sequence[int],
    eligible: Optional[Sequence[bool]] = None,
) -> List[Optional[int]]:
    """Attach the signed per-episode regret and its summary to ``stats``.

    Regret is ``agent_steps - oracle_steps`` with no clamp.  ``regret_negative``
    counts the episodes an agent finished in fewer primitive actions than the
    ceiling; with an exact oracle that count should be zero, so a non-zero one
    reports a broken ceiling rather than a strong agent.
    """
    if len(series["steps"]) != len(oracle_steps):
        raise ValueError(
            "Cannot compute paired regret from unequal episode arrays: "
            f"agent={len(series['steps'])}, oracle={len(oracle_steps)}"
        )
    if eligible is None:
        eligible = [True] * len(oracle_steps)
    if len(eligible) != len(oracle_steps):
        raise ValueError(
            "Regret eligibility mask must match the episode arrays: "
            f"eligible={len(eligible)}, oracle={len(oracle_steps)}"
        )
    regret_series: List[Optional[int]] = [
        int(s) - int(o) if ok else None
        for s, o, ok in zip(series["steps"], oracle_steps, eligible)
    ]
    valid_regrets = [r for r in regret_series if r is not None]
    series["regret"] = regret_series
    stats["regret_eligible_episodes"] = len(valid_regrets)
    stats["regret_excluded_episodes"] = len(regret_series) - len(valid_regrets)
    stats["regret_mean"] = float(np.mean(valid_regrets)) if valid_regrets else None
    stats["regret_std"] = float(np.std(valid_regrets)) if valid_regrets else None
    stats["regret_ci"] = bootstrap_mean_ci(valid_regrets) if valid_regrets else {
        "mean": None, "ci_lower": None, "ci_upper": None,
    }
    stats["regret_negative"] = int(sum(1 for r in valid_regrets if r < 0))
    stats["regret_min"] = int(min(valid_regrets)) if valid_regrets else None
    return regret_series


def _regret_eligibility(
    series: dict,
    oracle_series: dict,
    *,
    oracle_mode: str,
    goal_change_mode: str,
    change_severity: str,
) -> List[bool]:
    """Episodes on which the oracle is a successful matched-task optimum.

    A decoy never changes the rewarded task, so a successful exact static
    collection plan remains an optimum regardless of announcement timing.  A
    non-decoy dynamic task is eligible only when both controllers experienced
    the same binding anchored schedule and the oracle actually used its
    release-constrained clairvoyant plan.  If neither controller experienced a
    change, the task is static and eligible too.
    """
    n = len(oracle_series["steps"])
    fields = (
        oracle_series.get("success", []),
        oracle_series.get("change_fired", []),
        oracle_series.get("scheduled_change_step", []),
        oracle_series.get("clairvoyant", []),
        series.get("change_fired", []),
        series.get("scheduled_change_step", []),
    )
    if any(len(values) != n for values in fields):
        raise ValueError("Incomplete per-episode provenance for oracle regret")
    eligible: List[bool] = []
    for i in range(n):
        if oracle_mode != "exact" or not oracle_series["success"][i]:
            eligible.append(False)
            continue
        oracle_fired = bool(oracle_series["change_fired"][i])
        agent_fired = bool(series["change_fired"][i])
        if change_severity == "decoy":
            eligible.append(True)
            continue
        if not oracle_fired and not agent_fired:
            eligible.append(True)
            continue
        matched_anchor = (
            goal_change_mode in CLAIRVOYANT_MODES
            and oracle_fired
            and agent_fired
            and bool(oracle_series["clairvoyant"][i])
            and oracle_series["scheduled_change_step"][i]
                == series["scheduled_change_step"][i]
        )
        eligible.append(bool(matched_anchor))
    return eligible


class WatchdogTerminationWrapper:
    """Wraps any termination strategy with a step-count safety watchdog."""
    def __init__(self, base_strategy, max_option_steps: int = 30):
        self.base = base_strategy
        self.max_option_steps = max_option_steps

    def reset(self):
        self.base.reset()

    def should_terminate(
        self,
        state: dict,
        active_option,
        current_goal: str,
        mismatch_signal: float,
        step_count: int,
        goal_changed: bool = False,
    ) -> bool:
        if step_count >= self.max_option_steps:
            return True
        return self.base.should_terminate(
            state=state,
            active_option=active_option,
            current_goal=current_goal,
            mismatch_signal=mismatch_signal,
            step_count=step_count,
            goal_changed=goal_changed,
        )


def _true_order(env: MultiItemEnv) -> List[str]:
    """Outstanding items that the environment actually rewards.

    A decoy changes only the *announced* order; ``true_unfulfilled_order`` is
    the objective that earns reward, so an oracle pursuing it needs no special
    handling for decoy windows.  Falls back to the announced order on an
    environment that predates the split.
    """
    true_order = getattr(env, "true_unfulfilled_order", None)
    if true_order is not None:
        return list(true_order)
    return list(env.unfulfilled_order)


# Kept as an alias for callers that still import the old name.
_clairvoyant_order = _true_order


def _exposure(env: MultiItemEnv) -> Dict[str, object]:
    """Did this controller actually experience the order change?

    The environment fires the planned intervention at most once per episode and
    records why it did not when it could not (``order_change_skip_reason``: the
    planned item was already collected by this controller, or no unused item met
    the severity's detour rule).  A skipped episode is a no-change episode, so
    paired comparisons need to know per controller how many there were.

    The scheduled step and the anchor distance travel alongside: under anchored
    timing they are the same for every controller on a seed, so a disagreement
    between the rows of the exposure table is itself the diagnostic.
    """
    fired = len(getattr(env, "order_change_history", []) or []) > 0
    return {
        "change_fired": fired,
        "skip_reason": None if fired else getattr(env, "order_change_skip_reason", None),
        "scheduled_change_step": getattr(env, "_scheduled_change_step", None),
        "anchor_distance": getattr(env, "anchor_distance", None),
        "intervention_manifest": env.intervention_manifest(),
    }


def _record_exposure(series: Dict[str, Any], env: MultiItemEnv) -> None:
    """Append this controller's exposure to its raw series."""
    exposure = _exposure(env)
    for key, value in exposure.items():
        series[key].append(value)


def _exposure_summary(
    change_fired: List[bool],
    skip_reasons: List[Optional[str]],
    scheduled_steps: Optional[List[Optional[int]]] = None,
    anchor_distances: Optional[List[Optional[int]]] = None,
) -> Dict[str, object]:
    """Per-agent exposure counts for the metrics block and the sweep."""
    skipped: Dict[str, int] = {}
    for fired, reason in zip(change_fired, skip_reasons):
        if not fired:
            skipped[reason or "not_triggered"] = skipped.get(reason or "not_triggered", 0) + 1
    n = len(change_fired)
    summary: Dict[str, object] = {
        "episodes": n,
        "episodes_with_change": int(sum(change_fired)),
        "change_rate": (float(sum(change_fired)) / n) if n else 0.0,
        "skipped": skipped,
    }
    for key, values in (
        ("scheduled_change_step_mean", scheduled_steps),
        ("anchor_distance_mean", anchor_distances),
    ):
        present = [v for v in (values or []) if v is not None]
        summary[key] = float(np.mean(present)) if present else None
    return summary


# Change-step modes whose schedule is not merely fixed at reset but *binding*:
# the fire step is below the action distance to the item being removed, so no
# controller can collect it first and the intervention lands in every episode.
CLAIRVOYANT_MODES = ("anchored", "anchored_random")


def _change_schedule(env: MultiItemEnv) -> Optional[Dict[str, Any]]:
    """The whole intervention, as known at reset, or ``None`` if it is not.

    Under an anchored mode with ``selection_reference="initial_agent"`` the
    environment decides at reset which item leaves the order, what replaces it
    and on which step, all from seed-determined quantities — and the step is
    early enough that the intervention is guaranteed to happen.

    Fixed and random timing fix the schedule at reset too, but do not make it
    binding, so they are deliberately excluded.  A controller that collects the
    planned item before the step gets no change at all, and measured against an
    oracle that planned for the change it never had, it beats the ceiling by a
    wide margin: at ``fixed_change_step=25`` the agents skipped the change in
    every episode while the oracle waited for a replacement that only its own
    episode ever saw.  Progress-conditioned timing has no reset-time schedule at
    all.  Both fall back to the non-clairvoyant controller.
    """
    config = getattr(env, "_multi_goal_change_config", None) or {}
    if not config:
        return None
    mode = config.get("change_step_mode", "fixed")
    if mode not in CLAIRVOYANT_MODES:
        return None
    if getattr(env, "selection_reference", "initial_agent") != "initial_agent":
        return None
    step = getattr(env, "_scheduled_change_step", None)
    replaced = getattr(env, "planned_replaced_item", None)
    replacement = getattr(env, "planned_replacement", None)
    if step is None or replaced is None or replacement is None:
        return None
    return {
        "mode": mode,
        "step": int(step),
        "replaced": replaced,
        "replacement": replacement,
        "severity": getattr(env, "planned_severity", None),
    }


def _final_true_order(env: MultiItemEnv, schedule: Dict[str, Any]) -> List[str]:
    """The rewarded order the schedule ends at, in the order's own listing.

    A decoy only ever moves the *announced* order, so the rewarded set it ends
    at is the one it started from.  Conflicting and compatible changes swap the
    planned item for its planned replacement.
    """
    order = list(getattr(env, "true_target_order", None) or env.target_order)
    if schedule["severity"] != "decoy" and schedule["replaced"] in order:
        order[order.index(schedule["replaced"])] = schedule["replacement"]
    collected = set(getattr(env, "collected_items", []) or [])
    return [c for c in order if c not in collected]


def _greedy_oracle_action(
    state: dict,
    targets: List[str],
    oracles: Dict[str, ActionDistanceOracle],
) -> Tuple[Optional[int], Optional[str]]:
    """Nearest-outstanding-item controller: the ``--oracle greedy`` baseline.

    Returns ``(action, target_colour)``, or ``(None, None)`` when no outstanding
    item has a labellable single-target plan.
    """
    best_target, best_distance = None, None
    for color in targets:
        oracle = oracles.setdefault(color, ActionDistanceOracle(color))
        d = oracle.distance(state)
        if d is None:
            continue
        if best_distance is None or d < best_distance:
            best_target, best_distance = color, d
    if best_target is None:
        return None, None
    acts = oracles[best_target].optimal_actions(state)
    action = acts[0] if acts else PICKUP_ACTION  # pickup if facing target
    return action, best_target


def _exact_oracle_action(state: dict, targets: List[str]) -> Tuple[Optional[int], Optional[str]]:
    """Optimal set-collection controller: the ``--oracle exact`` default.

    The plan minimises the primitive actions needed to collect *all* of
    ``targets``, so the visiting order is chosen globally rather than by
    repeatedly hopping to whichever item happens to be nearest.  Returns
    ``(action, target_colour)``; the colour is the item a ``pickup`` would
    take and is ``None`` for every other action.
    """
    _total, action = plan_collect_all(state, targets)
    if action is None:
        return None, None
    if action == PICKUP_ACTION:
        return action, item_in_front(state)
    return action, None


def run_bfs_oracle_episode(
    env: MultiItemEnv,
    max_steps: int,
    mode: str = "exact",
    clairvoyance: str = "schedule",
) -> Tuple[bool, int, int, float, int, int, int, bool]:
    """Run one matched episode for the action-oracle ceiling baseline.

    Both controllers plan over primitive actions (position *and* heading, so
    turns are charged) and pursue the *rewarded* order (see :func:`_true_order`),
    so a decoy announcement never diverts them.  They differ in how the *set* is
    handled:

    ``exact``
        The shortest action sequence that collects every outstanding item, over
        all visiting orders and with collected keys removed from the grid
        (:func:`~hrl_termination.oracle.multi_item_oracle.plan_collect_all`).
        This is the controller regret is measured against.
    ``greedy``
        The previous behaviour: head for whichever outstanding item is nearest
        by single-target action distance, re-evaluated each step.  Nearest
        neighbour over a set is not optimal, so this is retained only for
        comparison.

    Decoys
    ------
    Under the false-announcement model a decoy changes only what is announced;
    picking up an item of the rewarded order is accepted at any time.  The oracle
    therefore never waits out a decoy window (an earlier version did, and lost up
    to ``decoy_duration`` steps to any agent that simply kept going).

    Clairvoyance about the schedule
    ------------------------------
    ``clairvoyance="schedule"`` (the default) hands the ceiling controller what
    anchored timing already fixed at reset: at step T the item X leaves the
    rewarded order and Y enters, and T is early enough that this is going to
    happen whatever the controller does.  It then plans, once at
    reset, the shortest sequence that collects the order the episode *ends*
    with, so it never spends actions walking toward an item that is about to be
    taken off the order — which is exactly how an exact planner ended up beaten
    by ordinary agents, since it is the controller that commits hardest to the
    item the intervention removes.  Y is not rewarded before T, so the plan is
    the release-constrained optimum
    (:func:`~hrl_termination.oracle.multi_item_oracle.plan_collect_all_with_release`),
    not the unconstrained one with the illegal pickups patched out: deferring or
    waiting on the spot are both sometimes worse than a different visiting order,
    so a patched plan is not a ceiling.  Any waits the optimum does contain are
    counted in ``pre_change_waits``.  For a decoy the rewarded order never moves,
    so the plan is the ordinary one and clairvoyance changes nothing.  Fixed,
    random and progress-conditioned timing fall back to ``clairvoyance="none"``,
    which plans over the current rewarded set at every step exactly as before
    (see :func:`_change_schedule` for why the first two are excluded).
    ``--oracle greedy`` is left non-clairvoyant either way: it is kept only as
    the historical nearest-item comparison, not as a ceiling.

    A no-op guard covers the case where no outstanding item has a labellable
    plan at all (for example the agent shares a cell with a key, which the
    action-distance planner treats as impassable).  Ending the episode there
    would score a perfectly recoverable state as a failure, so the oracle waits
    a step instead; the count of such steps is returned so a non-zero value shows
    up as the anomaly it is.

    Returns ``(success, steps, items, reward, steps_after_change, stalled_steps,
    pre_change_waits, clairvoyant)``.  ``steps_after_change`` is the number of
    primitive actions the oracle still needed once the order change had been
    announced, and is the denominator of ``wasted_steps_ratio``.  As in the
    single-goal clairvoyant oracle, decoy announcements do not count as a change,
    and an episode the oracle finishes before any change contributes its whole
    length.  ``stalled_steps`` counts the no-ops issued by the guard above,
    ``pre_change_waits`` the ones spent waiting for Y to become rewarded, and
    ``clairvoyant`` says whether the schedule was actually available.
    """
    obs, info = env.reset()
    state = env.get_grid_state()
    ep_steps = 0
    ep_reward = 0.0
    done = False
    change_step: Optional[int] = None
    stalled_steps = 0
    pre_change_waits = 0
    oracles: Dict[str, ActionDistanceOracle] = {}

    schedule = (
        _change_schedule(env)
        if clairvoyance == "schedule" and mode != "greedy" else None
    )
    clairvoyant = schedule is not None
    scripted: List[int] = []
    if clairvoyant:
        final_order = _final_true_order(env, schedule)
        released = (
            schedule["replacement"]
            if schedule["replacement"] not in _true_order(env) else None
        )
        total, scripted = plan_collect_all_with_release(
            state, final_order, released, schedule["step"]
        )
        if total >= UNREACHABLE:
            # No plan for the final order: fall back to replanning each step.
            clairvoyant, scripted = False, []

    while not done and ep_steps < max_steps:
        targets = _true_order(env)
        if not targets:
            break

        if scripted:
            action = scripted.pop(0)
            if action == WAIT_ACTION:
                pre_change_waits += 1
        else:
            if mode == "greedy":
                action, _pickup_color = _greedy_oracle_action(state, targets, oracles)
            else:
                action, _pickup_color = _exact_oracle_action(state, targets)

            if action is None:
                if not _true_order(env):
                    break
                action = WAIT_ACTION
                stalled_steps += 1

        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        ep_steps += 1
        state = env.get_grid_state()
        done = terminated or truncated
        event = info.get("order_change_event")
        if event is not None and change_step is None:
            severity = (
                event.severity.value if hasattr(event.severity, "value")
                else str(event.severity)
            )
            if severity != "decoy":
                change_step = ep_steps

    success = len(state.get("true_unfulfilled_order", state.get("unfulfilled_order", []))) == 0
    items = len(state.get("collected_items", []))
    steps_after_change = (
        ep_steps if change_step is None else max(0, ep_steps - change_step)
    )
    return (
        success, ep_steps, items, ep_reward, steps_after_change, stalled_steps,
        pre_change_waits, clairvoyant,
    )


def run_reactive_navigation_episode(
    env: MultiItemEnv,
    primitive_agent: GoalConditionedDQN,
    max_steps: int,
    target_mode: str = "nearest",
) -> Tuple[bool, int, int, float]:
    """Run the one-step reactive goal-conditioned navigation baseline.

    ``target_mode`` decides which outstanding item the reactive policy is
    conditioned on, re-evaluated at every primitive step:

    ``nearest``
        The outstanding item that is cheapest to reach in primitive actions.
        The order is a set, so this is the choice the HRL meta-policy is also
        free to make; conditioning this baseline on it keeps the comparison fair.
    ``first``
        ``unfulfilled_order[0]``, the previous behaviour.  Kept so the earlier
        numbers stay reproducible.
    """
    obs, info = env.reset()
    state = env.get_grid_state()
    ep_steps = 0
    ep_reward = 0.0
    done = False
    prev_action: int | None = None

    while not done and ep_steps < max_steps:
        unfulfilled = state.get("unfulfilled_order", [])
        if not unfulfilled:
            break
        # Flat reactive choice: directly act toward one outstanding item.
        current_target = unfulfilled[0]
        if target_mode == "nearest":
            nearest, _distance = nearest_item_actions(
                state["agent_pos"],
                state["agent_dir"],
                list(unfulfilled),
                state.get("key_cells", state["key_positions"]),
                state["walkable"],
                key_obstacles(state),
            )
            if nearest is not None:
                current_target = nearest
        state["prev_action"] = prev_action
        action = primitive_agent.act(state, current_target)
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        prev_action = action
        ep_steps += 1
        state = env.get_grid_state()
        done = terminated or truncated

    success = len(state.get("true_unfulfilled_order", state.get("unfulfilled_order", []))) == 0
    items = len(state.get("collected_items", []))
    return success, ep_steps, items, ep_reward


# Legacy import name for notebooks; reported artifacts never call this a
# learned flat compound-task policy.
run_flat_rl_episode = run_reactive_navigation_episode


def run_hrl_episode(
    env: MultiItemEnv,
    meta_policy: SMDPMetaPolicyDQN,
    options_dict: dict,
    termination_strategy,
    max_steps: int,
    goal_colors: List[str],
    signal_detector,
    diagnostic_detectors: Optional[Dict[str, object]] = None,
    taus: Tuple[float, ...] = (0.3, 0.5, 0.7),
    collect_step_records: bool = False,
    episode_id: Optional[int] = None,
) -> dict:
    """Run one matched episode for HRL under a specified termination strategy.

    Parameters
    ----------
    signal_detector : MismatchDetector
        The detector belonging to *this* strategy: its score M(s, o, g) is the
        ``mismatch_signal`` handed to ``should_terminate``.  Each strategy
        carries its own, so one run can evaluate several detectors.
    diagnostic_detectors : dict, optional
        Extra detectors evaluated at every step purely for the detection-delay /
        detection-false-positive / ROC statistics.  They never influence
        behaviour.
    taus : tuple of float
        Threshold grid at which detection is declared for the diagnostics.
    collect_step_records : bool
        Whether to keep step-level detector scores for ROC/PR analysis.
    episode_id : int, optional
        Episode index stamped on every step record, so ROC bootstraps can
        resample whole episodes instead of correlated steps.

    Returns
    -------
    dict
        Episode outcome plus the detection/decision diagnostics.  ``events``
        carries one entry per order-change announcement, labelled by whether the
        option running at that moment was actually invalidated by it, which is
        what the false-positive accounting is defined on.
    """
    obs, info = env.reset()
    state = env.get_grid_state()
    ep_steps = 0
    switches = 0
    natural_completions = 0
    wasted_steps = 0
    switch_timestamps: List[int] = []
    ep_reward = 0.0
    done = False
    termination_strategy.reset()

    signal_name = getattr(signal_detector, "name", None)
    detectors = diagnostic_detectors or {}
    change_step: Optional[int] = None
    change_severity: Optional[str] = None
    # first_detection[detector][tau] = first step >= t* at which M > tau
    first_detection: Dict[str, Dict[float, Optional[int]]] = {
        name: {tau: None for tau in taus} for name in detectors
    }
    decision_step: Optional[int] = None
    step_records: List[dict] = []
    # One entry per order-change announcement.  ``current_event`` is the most
    # recent one and collects the fire times used for the TP/FP accounting;
    # ``open_event`` is the one whose ROC observation window is still running,
    # which ends when the option is re-pointed at a valid target (invalidating
    # events) or when the announcement reverts / the episode ends.
    events: List[dict] = []
    current_event: Optional[dict] = None
    open_event: Optional[dict] = None

    while not done and ep_steps < max_steps:
        # High-level Master Policy selects next sub-goal option
        opt_idx = meta_policy.select_option_index(state, eval_mode=True)
        chosen_color = goal_colors[opt_idx]
        active_option = options_dict[chosen_color]
        active_option.reset()

        while not done and ep_steps < max_steps:
            # Obsolescence is judged on the state the action was chosen in, so
            # the step that fulfils the option's own target never counts as
            # wasted even though the target leaves the order during it.
            change_already_announced = change_step is not None
            target_outstanding = chosen_color in state.get(
                "true_unfulfilled_order", state.get("unfulfilled_order", [])
            )
            collected_before = set(state.get("collected_items", []))

            action = active_option.policy(state)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_steps += 1
            state = env.get_grid_state()
            done = terminated or truncated

            if change_already_announced and not target_outstanding:
                wasted_steps += 1

            # Option validity, the ground truth the labels are keyed on. The
            # step that fulfils the option's own target is not an invalidation:
            # the target leaves the order because the option succeeded.
            fulfilled_this_step = (
                chosen_color in state.get("collected_items", [])
                and chosen_color not in collected_before
            )
            if fulfilled_this_step:
                invalidated_true = invalidated_announced = False
            else:
                invalidated_true, invalidated_announced = option_invalidation_flags(
                    chosen_color, state, env
                )

            # Record the order-change announcement and open its window.
            event = info.get("order_change_event")
            event_fired = event is not None
            if event_fired:
                severity_name = (
                    event.severity.value if hasattr(event.severity, "value")
                    else str(event.severity)
                )
                if change_step is None:
                    change_step = ep_steps
                    change_severity = severity_name
                current_event = {
                    "event_index": len(events),
                    "step": ep_steps,
                    "severity": severity_name,
                    "is_decoy": bool(getattr(event, "is_decoy", False)),
                    "detour": getattr(event, "detour", None),
                    "option_at_fire": chosen_color,
                    "option_invalidated_true": bool(invalidated_true),
                    "option_invalidated_announced": bool(invalidated_announced),
                    # First crossing / switch at or after the event while the
                    # running option was genuinely invalidated (the true
                    # positive), and the first one while it was still valid
                    # (the false positive).
                    "detection_step": {
                        name: {tau: None for tau in taus} for name in detectors
                    },
                    "detection_step_while_valid": {
                        name: {tau: None for tau in taus} for name in detectors
                    },
                    "decision_step": None,
                    "decision_step_while_valid": None,
                    "window_steps": 0,
                }
                events.append(current_event)
                open_event = current_event
            elif open_event is not None:
                if open_event["option_invalidated_true"]:
                    if not invalidated_true:
                        open_event = None       # option re-pointed at a valid target
                elif info.get("order_changed", False):
                    open_event = None           # the announcement reverted

            if open_event is not None:
                open_event["window_steps"] += 1

            # 1. Check natural option completion (key collected / target reached).
            # This is beta_o, not the objective-aware beta, so it is counted
            # separately and never enters ``switches``.
            if active_option.termination(state) >= 1.0:
                natural_completions += 1
                break

            # 2. Detection diagnostics (Student 1); behaviour-neutral
            unfulfilled = state.get("unfulfilled_order", [])
            goal = current_external_goal(state, chosen_color)
            scores: Dict[str, float] = {}
            if detectors:
                scores = {
                    name: float(det.compute(state, active_option, goal))
                    for name, det in detectors.items()
                }
                after_change = change_step is not None and ep_steps >= change_step
                if after_change:
                    for name, score in scores.items():
                        for tau in taus:
                            if first_detection[name][tau] is None and score > tau:
                                first_detection[name][tau] = ep_steps
                if open_event is not None:
                    key = (
                        "detection_step" if invalidated_true
                        else "detection_step_while_valid"
                    )
                    for name, score in scores.items():
                        per_tau = open_event[key][name]
                        for tau in taus:
                            if per_tau[tau] is None and score > tau:
                                per_tau[tau] = ep_steps
                if collect_step_records:
                    step_records.append({
                        "episode": episode_id,
                        "step": ep_steps,
                        "severity": change_severity if after_change else None,
                        "is_decoy": (
                            open_event["is_decoy"] if open_event is not None else None
                        ),
                        "detour": (
                            open_event["detour"] if open_event is not None else None
                        ),
                        "after_change": after_change,
                        "event_index": (
                            open_event["event_index"] if open_event is not None else None
                        ),
                        "option_is_obsolete": chosen_color not in unfulfilled,
                        "option_invalidated_true": bool(invalidated_true),
                        "option_invalidated_announced": bool(invalidated_announced),
                        "scores": scores,
                    })

            # 3. Objective-aware strategy termination check. The diagnostic pass
            # already scored every detector, so the strategy's own signal is
            # reused from there when available.
            mismatch = scores.get(signal_name)
            if mismatch is None:
                mismatch = float(signal_detector.compute(state, active_option, goal))

            should_term = termination_strategy.should_terminate(
                state=state,
                active_option=active_option,
                current_goal=goal,
                mismatch_signal=mismatch,
                step_count=active_option.steps_executed,
                goal_changed=info.get("order_changed", False),
            )

            if should_term:
                switches += 1
                switch_timestamps.append(ep_steps)
                if (
                    decision_step is None
                    and change_step is not None
                    and ep_steps >= change_step
                ):
                    decision_step = ep_steps
                if open_event is not None:
                    key = (
                        "decision_step" if invalidated_true
                        else "decision_step_while_valid"
                    )
                    if open_event[key] is None:
                        open_event[key] = ep_steps
                break

    # Compute chattering: switches occurring within <= 3 steps of previous switch
    chattering_count = 0
    for i in range(1, len(switch_timestamps)):
        if switch_timestamps[i] - switch_timestamps[i - 1] <= 3:
            chattering_count += 1

    success = len(state.get("true_unfulfilled_order", state.get("unfulfilled_order", []))) == 0
    items = len(state.get("collected_items", []))
    return {
        "success": success,
        "steps": ep_steps,
        "items": items,
        "switches": switches,
        "natural_completions": natural_completions,
        "wasted_steps": wasted_steps,
        "chatter": chattering_count,
        "reward": ep_reward,
        "change_step": change_step,
        "change_severity": change_severity,
        "detection_step": {
            name: {tau: first_detection[name][tau] for tau in taus}
            for name in detectors
        },
        "decision_step": decision_step,
        "events": events,
        "step_records": step_records,
    }


def compute_distributional_stats(
    ep_steps: List[int],
    ep_items: List[int],
    ep_switches: Optional[List[int]],
    ep_chatter: Optional[List[int]],
    ep_rewards: List[float],
    max_steps: int,
    zetas: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0),
    ep_natural: Optional[List[int]] = None,
    ep_wasted: Optional[List[int]] = None,
    ep_oracle_after_change: Optional[List[int]] = None,
) -> dict:
    """Compute rich distributional metrics including P50, P95, P99, timeout rate, and net returns."""
    steps_arr = np.array(ep_steps, dtype=float)
    n = len(steps_arr)
    timeouts = int(np.sum(steps_arr >= max_steps))

    stats = {
        "mean_steps": float(np.mean(steps_arr)),
        "std_steps": float(np.std(steps_arr)),
        "p50_steps": float(np.percentile(steps_arr, 50)),
        "p25_steps": float(np.percentile(steps_arr, 25)),
        "p75_steps": float(np.percentile(steps_arr, 75)),
        "p95_steps": float(np.percentile(steps_arr, 95)),
        "p99_steps": float(np.percentile(steps_arr, 99)),
        "timeout_count": timeouts,
        "timeout_rate": timeouts / n if n > 0 else 0.0,
        "mean_items": float(np.mean(ep_items)),
        "mean_env_reward": float(np.mean(ep_rewards)),
    }

    if ep_switches is not None:
        sw_arr = np.array(ep_switches, dtype=float)
        ch_arr = np.array(ep_chatter, dtype=float) if ep_chatter is not None else np.zeros_like(sw_arr)
        # ``mean_switches`` stays strategy-only (beta-triggered interruptions).
        # Natural option completions (beta_o firing because the target key was
        # collected) are reported separately, and their sum is the total number
        # of option terminations per episode.
        stats["mean_switches"] = float(np.mean(sw_arr))
        stats["std_switches"] = float(np.std(sw_arr))
        nat_arr = (
            np.array(ep_natural, dtype=float) if ep_natural is not None
            else np.zeros_like(sw_arr)
        )
        stats["mean_natural_completions"] = float(np.mean(nat_arr))
        stats["mean_total_terminations"] = float(np.mean(sw_arr + nat_arr))
        stats["mean_chattering"] = float(np.mean(ch_arr))
        stats["chattering_rate"] = float(np.sum(ch_arr) / np.sum(sw_arr)) if np.sum(sw_arr) > 0 else 0.0

        # Net Return across deliberation cost zeta
        stats["net_return"] = {}
        for zeta in zetas:
            net_ret = np.array(ep_rewards) - zeta * sw_arr
            stats["net_return"][f"zeta_{zeta:.1f}"] = float(np.mean(net_ret))
    else:
        stats["mean_switches"] = None
        stats["std_switches"] = None
        stats["mean_natural_completions"] = None
        stats["mean_total_terminations"] = None
        stats["mean_chattering"] = None
        stats["chattering_rate"] = None
        stats["net_return"] = {f"zeta_{z:.1f}": float(np.mean(ep_rewards)) for z in zetas}

    # Aliases under the single-goal track's metric names so downstream code can
    # use one vocabulary across the two tracks.
    stats["strategy_switching_frequency_mean"] = stats["mean_switches"]
    stats["strategy_switching_frequency_std"] = stats["std_switches"]

    # Wasted steps: primitive steps taken after the change while the active
    # option's target was no longer in the order.
    if ep_wasted is not None:
        wasted_arr = np.array(ep_wasted, dtype=float)
        stats["wasted_steps_mean"] = float(np.mean(wasted_arr))
        stats["wasted_steps_std"] = float(np.std(wasted_arr))
        if ep_oracle_after_change is not None:
            ratios = [
                w / o
                for w, o in zip(ep_wasted, ep_oracle_after_change)
                if o > 0
            ]
            stats["wasted_steps_ratio"] = (
                float(np.mean(ratios)) if ratios else None
            )
            stats["oracle_steps_after_change_mean"] = float(
                np.mean(ep_oracle_after_change)
            )
        else:
            stats["wasted_steps_ratio"] = None
    else:
        stats["wasted_steps_mean"] = None
        stats["wasted_steps_std"] = None
        stats["wasted_steps_ratio"] = None

    return stats


BENIGN_SEVERITIES = ("compatible", "decoy")


def _rate(flags: List[float]) -> Optional[float]:
    return float(np.mean(flags)) if flags else None


def _mean_std(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values))


def compute_event_diagnostics(
    episodes: List[dict],
    detector_names: List[str],
    taus: Tuple[float, ...],
) -> dict:
    """Detection / decision statistics with the change EVENT as the unit.

    The positive class is an event that actually invalidated the option running
    when it fired; every other event (a decoy, a compatible change that left the
    pursued item alone, a conflicting change that replaced an item the option
    was not pursuing) is a negative, and firing on one is a false positive.
    A true positive is a crossing / switch at or after the event while the
    option really was invalidated; a false positive is one while the option was
    still serving the true objective.  A severity-name breakdown is reported
    alongside so the two views can be compared directly.
    """
    events = [
        {**ev, "episode": ep.get("episode")}
        for ep in episodes
        for ev in ep.get("events", [])
    ]
    invalidating = [ev for ev in events if ev["option_invalidated_true"]]
    valid = [ev for ev in events if not ev["option_invalidated_true"]]

    def _fired(subset: List[dict], key: str, name: str, tau: float) -> List[float]:
        return [
            1.0 if ev[key].get(name, {}).get(tau) is not None else 0.0
            for ev in subset
        ]

    detection: Dict[str, Dict[str, dict]] = {}
    for name in detector_names:
        per_tau: Dict[str, dict] = {}
        for tau in taus:
            delays = [
                ev["detection_step"][name][tau] - ev["step"]
                for ev in invalidating
                if ev["detection_step"].get(name, {}).get(tau) is not None
            ]
            delay_mean, delay_std = _mean_std(delays)
            per_tau[f"tau_{tau:g}"] = {
                "detection_true_positive_rate": _rate(
                    _fired(invalidating, "detection_step", name, tau)
                ),
                "detection_false_positive_rate": _rate(
                    _fired(valid, "detection_step_while_valid", name, tau)
                ),
                "detection_delay_mean": delay_mean,
                "detection_delay_std": delay_std,
                "num_invalidating_events": len(invalidating),
                "num_non_invalidating_events": len(valid),
                "num_detected_invalidating": len(delays),
            }
        detection[name] = per_tau

    decision_delays = [
        ev["decision_step"] - ev["step"]
        for ev in invalidating
        if ev["decision_step"] is not None
    ]
    dec_mean, dec_std = _mean_std(decision_delays)

    def _either(ev: dict, key_a: str, key_b: str, name: str, tau: float) -> float:
        fired = (
            ev[key_a].get(name, {}).get(tau) is not None
            or ev[key_b].get(name, {}).get(tau) is not None
        )
        return 1.0 if fired else 0.0

    by_severity: Dict[str, dict] = {}
    for severity in ("conflicting", "compatible", "decoy"):
        subset = [ev for ev in events if ev["severity"] == severity]
        if not subset:
            continue
        sev_detection: Dict[str, Dict[str, dict]] = {}
        for name in detector_names:
            sev_detection[name] = {
                f"tau_{tau:g}": {
                    "detection_rate": _rate([
                        _either(
                            ev, "detection_step", "detection_step_while_valid",
                            name, tau,
                        )
                        for ev in subset
                    ]),
                }
                for tau in taus
            }
        by_severity[severity] = {
            "num_events": len(subset),
            "num_invalidating": sum(
                1 for ev in subset if ev["option_invalidated_true"]
            ),
            "num_announced_invalidating": sum(
                1 for ev in subset if ev["option_invalidated_announced"]
            ),
            "decision_rate": _rate([
                1.0 if (
                    ev["decision_step"] is not None
                    or ev["decision_step_while_valid"] is not None
                ) else 0.0
                for ev in subset
            ]),
            "detection": sev_detection,
        }

    # The C4 discrepancy as a count: how often the severity name and the option's
    # actual validity disagree.
    crosstab = {
        "conflicting_not_invalidating": sum(
            1 for ev in events
            if ev["severity"] == "conflicting" and not ev["option_invalidated_true"]
        ),
        "conflicting_invalidating": sum(
            1 for ev in events
            if ev["severity"] == "conflicting" and ev["option_invalidated_true"]
        ),
        "compatible_invalidating": sum(
            1 for ev in events
            if ev["severity"] == "compatible" and ev["option_invalidated_true"]
        ),
        "compatible_not_invalidating": sum(
            1 for ev in events
            if ev["severity"] == "compatible" and not ev["option_invalidated_true"]
        ),
        "decoy_invalidating": sum(
            1 for ev in events
            if ev["severity"] == "decoy" and ev["option_invalidated_true"]
        ),
        "decoy_announced_invalidating": sum(
            1 for ev in events
            if ev["severity"] == "decoy" and ev["option_invalidated_announced"]
        ),
        "num_events": len(events),
    }

    return {
        "unit": "change_event",
        "num_events": len(events),
        "num_invalidating_events": len(invalidating),
        "num_non_invalidating_events": len(valid),
        "detection": detection,
        "decision_true_positive_rate": _rate(
            [1.0 if ev["decision_step"] is not None else 0.0 for ev in invalidating]
        ),
        "decision_false_positive_rate": _rate(
            [
                1.0 if ev["decision_step_while_valid"] is not None else 0.0
                for ev in valid
            ]
        ),
        "decision_delay_mean": dec_mean,
        "decision_delay_std": dec_std,
        "by_severity": by_severity,
        "severity_validity_crosstab": crosstab,
    }


def compute_diagnostics(
    episodes: List[dict],
    detector_names: List[str],
    taus: Tuple[float, ...],
) -> dict:
    """Aggregate detection (Student 1) and decision (Student 2) statistics.

    The primary rates are the event-level, option-validity ones: an event is a
    positive when the change actually invalidated the option that was running,
    and a firing on any other event is a false positive.  The episode-level
    severity-name rates the benchmark used to report are kept under
    ``*_by_severity`` so the two accountings can be compared.
    """
    with_change = [ep for ep in episodes if ep.get("change_step") is not None]
    benign = [ep for ep in with_change if ep.get("change_severity") in BENIGN_SEVERITIES]
    conflicting = [ep for ep in with_change if ep.get("change_severity") == "conflicting"]

    def _delay(ep, step_key_value):
        return None if step_key_value is None else step_key_value - ep["change_step"]

    detection: Dict[str, Dict[str, dict]] = {}
    for name in detector_names:
        per_tau: Dict[str, dict] = {}
        for tau in taus:
            fp = [
                1.0 if ep["detection_step"].get(name, {}).get(tau) is not None else 0.0
                for ep in benign
            ]
            tp = [
                1.0 if ep["detection_step"].get(name, {}).get(tau) is not None else 0.0
                for ep in conflicting
            ]
            delays = [
                d for d in (
                    _delay(ep, ep["detection_step"].get(name, {}).get(tau))
                    for ep in conflicting
                ) if d is not None
            ]
            per_tau[f"tau_{tau:g}"] = {
                "detection_false_positive_rate": float(np.mean(fp)) if fp else None,
                "detection_true_positive_rate": float(np.mean(tp)) if tp else None,
                "detection_delay_mean": float(np.mean(delays)) if delays else None,
                "detection_delay_std": float(np.std(delays)) if delays else None,
                "num_benign_episodes": len(benign),
                "num_conflicting_episodes": len(conflicting),
                "num_detected_conflicting": len(delays),
            }
        detection[name] = per_tau

    decision_fp = [1.0 if ep.get("decision_step") is not None else 0.0 for ep in benign]
    decision_delays = [
        _delay(ep, ep.get("decision_step"))
        for ep in with_change
        if ep.get("decision_step") is not None
    ]
    conflicting_decisions = [
        1.0 if ep.get("decision_step") is not None else 0.0 for ep in conflicting
    ]

    by_severity = {
        "unit": "episode",
        "num_episodes_with_change": len(with_change),
        "num_benign_episodes": len(benign),
        "num_conflicting_episodes": len(conflicting),
        "detection": detection,
        "decision_false_positive_rate": (
            float(np.mean(decision_fp)) if decision_fp else None
        ),
        "decision_true_positive_rate": (
            float(np.mean(conflicting_decisions)) if conflicting_decisions else None
        ),
        "decision_delay_mean": (
            float(np.mean(decision_delays)) if decision_delays else None
        ),
        "decision_delay_std": (
            float(np.std(decision_delays)) if decision_delays else None
        ),
    }

    event_level = compute_event_diagnostics(episodes, detector_names, taus)

    # Primary keys carry the validity-based, event-level numbers; the old
    # severity-name accounting keeps the same key names under a suffix.
    return {
        "definition": (
            "positives are change events that invalidated the option running "
            "when they fired; every other event is a negative, whatever the "
            "generator called its severity"
        ),
        "num_episodes_with_change": len(with_change),
        "num_events": event_level["num_events"],
        "num_invalidating_events": event_level["num_invalidating_events"],
        "num_non_invalidating_events": event_level["num_non_invalidating_events"],
        "num_benign_episodes": by_severity["num_benign_episodes"],
        "num_conflicting_episodes": by_severity["num_conflicting_episodes"],
        "detection": event_level["detection"],
        "decision_false_positive_rate": event_level["decision_false_positive_rate"],
        "decision_true_positive_rate": event_level["decision_true_positive_rate"],
        "decision_delay_mean": event_level["decision_delay_mean"],
        "decision_delay_std": event_level["decision_delay_std"],
        "severity_validity_crosstab": event_level["severity_validity_crosstab"],
        "event_level_by_severity": event_level["by_severity"],
        "detection_by_severity": by_severity["detection"],
        "decision_false_positive_rate_by_severity": (
            by_severity["decision_false_positive_rate"]
        ),
        "decision_true_positive_rate_by_severity": (
            by_severity["decision_true_positive_rate"]
        ),
        "decision_delay_mean_by_severity": by_severity["decision_delay_mean"],
        "decision_delay_std_by_severity": by_severity["decision_delay_std"],
        "by_severity": by_severity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Item Sequential Order Benchmark.")
    parser.add_argument("--dqn_checkpoint", required=True)
    parser.add_argument("--meta_checkpoint", default=None)
    parser.add_argument("--learned_checkpoint", default=None)
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--layout", choices=["open", "four_rooms"], default="four_rooms")
    parser.add_argument(
        "--num_keys", type=int, default=None,
        help="Defaults to the primitive DQN checkpoint's own palette size; "
             "passing a value that disagrees with it is an error.",
    )
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help="'uniform' scatters the keys over free interior cells; 'rooms' "
             "reproduces the old one-key-per-room layout (max 4 keys).",
    )
    parser.add_argument("--order_length", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument(
        "--goal_change_mode",
        choices=["fixed", "random", "progress_conditioned", "anchored", "anchored_random"],
        default="fixed",
    )
    parser.add_argument("--goal_change_step", type=int, default=35)
    parser.add_argument("--goal_change_range", type=int, nargs=2, default=[10, 60], help="Range for random change step [min, max]")
    parser.add_argument(
        "--anchor_fraction", type=float, default=0.5,
        help="Fraction of the action distance to the planned replaced item at "
             "which an --goal_change_mode anchored change fires.",
    )
    parser.add_argument(
        "--anchor_window", type=float, nargs=2, default=[0.25, 0.75],
        help="Fraction window an anchored_random change is drawn from.",
    )
    parser.add_argument("--change_severity", choices=["conflicting", "compatible", "decoy"], default="conflicting")
    parser.add_argument("--decoy_duration", type=int, default=10)
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tie_margin", type=float, default=0.05,
                        help="Random tie-breaking among legal actions whose Q-value is within "
                             "this margin of the best (Q units). 0 = deterministic argmax.")
    parser.add_argument("--include_watchdog", action="store_true", default=True, help="Include learned_watchdog ablation")
    parser.add_argument("--no_watchdog", dest="include_watchdog", action="store_false")
    parser.add_argument("--watchdog_timeout", type=int, default=30)
    parser.add_argument("--include_bfs", action="store_true", default=False, help="Include the action oracle as an optimal ceiling baseline")
    parser.add_argument(
        "--oracle", choices=["exact", "greedy"], default="exact",
        help="Ceiling controller: 'exact' plans the whole outstanding set "
             "optimally; 'greedy' chains nearest-item legs (not optimal, kept "
             "for comparison).",
    )
    parser.add_argument(
        "--oracle_clairvoyance", choices=["schedule", "none"], default="schedule",
        help="'schedule' tells the exact oracle the intervention the environment "
             "fixed at reset under anchored timing with "
             "selection_reference=initial_agent, so it plans over the order the "
             "episode ends with instead of walking toward the item that is about "
             "to be removed. 'none' keeps the older behaviour. Fixed, random and "
             "progress-conditioned timing fall back to 'none': their change is "
             "not guaranteed to fire for every controller, so an oracle that "
             "planned for it would not be a ceiling. --oracle greedy is never "
             "clairvoyant.",
    )
    parser.add_argument(
        "--reactive_target", "--flat_target", dest="flat_target",
        choices=["nearest", "first"], default="nearest",
        help="Outstanding item the reactive navigation baseline is conditioned on: the "
             "nearest one by action distance, or unfulfilled_order[0].",
    )
    parser.add_argument(
        "--mismatch_type", nargs="+", choices=sorted(DETECTOR_CLASSES),
        default=sorted(DETECTOR_CLASSES),
        help="Detectors whose M(s, o, g) feeds the threshold strategies. One "
             "mismatch_threshold_<detector>_<tau> strategy is created per "
             "(detector, tau) pair.",
    )
    parser.add_argument(
        "--mismatch_thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7],
        help="Tau grid: one mismatch_threshold strategy per detector and value, "
             "and the thresholds at which detection statistics are reported.",
    )
    parser.add_argument(
        "--single_thread", action="store_true", default=False,
        help="Pin torch to one thread (set this when several benchmark "
             "processes run concurrently so they do not oversubscribe cores).",
    )
    parser.add_argument(
        "--no_detector_diagnostics", dest="detector_diagnostics",
        action="store_false", default=True,
        help="Skip the per-step evaluation of all four detectors (faster, but "
             "no detection-FP / detection-delay / ROC output).",
    )
    parser.add_argument(
        "--roc_strategy", default="goal_reached",
        help="Strategy whose step-level detector scores feed the ROC/PR curves. "
             "Defaults to goal_reached, under which the option persists after "
             "the change so post-change mismatch is actually observable.",
    )
    parser.add_argument(
        "--roc_bootstraps", type=int, default=500,
        help="Episode-clustered bootstrap resamples for the AUROC CI (0 to skip).",
    )
    parser.add_argument("--output_dir", default="results/multi_item_benchmark")
    args = parser.parse_args()

    if args.single_thread or os.environ.get("HRL_SINGLE_THREAD") == "1":
        torch.set_num_threads(1)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("WARNING: CUDA was requested but torch.cuda.is_available() is False. Falling back to CPU.", file=sys.stderr)
        args.device = "cpu"
    elif args.device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        print("WARNING: MPS was requested but is not available. Falling back to CPU.", file=sys.stderr)
        args.device = "cpu"

    # Load primitive DQN
    primitive_agent = GoalConditionedDQN.load(args.dqn_checkpoint, device=args.device)
    primitive_agent.eval_mode = True
    # Shared by reactive navigation and every RLNavigateTo option, so all agents are
    # affected identically and the strategy comparison stays paired.
    primitive_agent.set_tie_breaking(args.tie_margin, seed=args.seed)

    goal_colors = checkpoint_goal_colors(primitive_agent, args.num_keys)
    num_keys = len(goal_colors)
    options_dict = {
        color: RLNavigateToOption(color, primitive_agent)
        for color in goal_colors
    }

    # Load Master Meta-Policy
    meta_policy = SMDPMetaPolicyDQN(goal_colors=goal_colors, grid_size=args.grid_size, device=args.device)
    if args.meta_checkpoint:
        if not Path(args.meta_checkpoint).exists():
            raise FileNotFoundError(f"Meta-policy checkpoint not found: {args.meta_checkpoint}")
        print(f"Loading Master Meta-Policy from {args.meta_checkpoint}...")
        meta_policy.load(args.meta_checkpoint)

    # Mismatch detectors: the signal-consuming strategies each pick one, all
    # four are logged for diagnostics regardless.
    taus = tuple(sorted(set(float(t) for t in args.mismatch_thresholds)))
    signal_types = sorted(set(args.mismatch_type), key=sorted(DETECTOR_CLASSES).index)
    all_detectors = make_detectors()
    diagnostic_detectors = all_detectors if args.detector_diagnostics else {}
    detector_names = sorted(diagnostic_detectors)

    # Initialize strategies, each paired with the detector that feeds its
    # ``mismatch_signal``. The strategies below ignore the signal entirely, so
    # they run once and are pinned to the cheapest detector.
    strategies = {
        "fixed_duration": FixedDurationTermination(fixed_steps=15),
        "goal_reached": GoalReachedTermination(),
        "immediate": ImmediateTermination(),
        "value_based": ValueBasedTermination(deliberation_cost=2.0),
        "delib_cost_0": DeliberationCostTermination(base_cost=0.0),
        "delib_cost_2": DeliberationCostTermination(base_cost=2.0),
        "delib_cost_5": DeliberationCostTermination(base_cost=5.0),
        "option_critic": OptionCriticTermination(),
        "trio": TRIOTermination(base_penalty=6.0, decay_lambda=0.85),
    }
    strategy_detector_names: Dict[str, str] = {
        name: SIGNAL_FREE_STRATEGY_DETECTOR for name in strategies
    }
    for det_name in signal_types:
        for tau in taus:
            key = f"mismatch_threshold_{det_name}_{tau:g}"
            strategies[key] = MismatchThresholdTermination(threshold=tau)
            strategy_detector_names[key] = det_name

    if args.learned_checkpoint:
        if not Path(args.learned_checkpoint).exists():
            raise FileNotFoundError(f"Learned termination checkpoint not found: {args.learned_checkpoint}")
        print(f"Loading Learned Termination controller from {args.learned_checkpoint}...")
        learned_strat = LearnedTermination(
            goal_colors=goal_colors,
            grid_size=args.grid_size,
            checkpoint_path=args.learned_checkpoint,
            device=args.device,
        )
        if (
            learned_strat.training_estimator
            != LearnedTermination.SCIENTIFIC_TRAINING_ESTIMATOR
        ):
            raise ValueError(
                f"Learned checkpoint {args.learned_checkpoint} uses unsupported "
                f"training estimator {learned_strat.training_estimator!r}; "
                "retrain it with the current training pipeline before benchmarking."
            )
        # The learned controller consumes the binary goal-identity signal it
        # was trained on, whatever detectors the threshold sweep uses.
        strategies["learned"] = learned_strat
        strategy_detector_names["learned"] = LEARNED_STRATEGY_DETECTOR
        if args.include_watchdog:
            strategies["learned_watchdog"] = WatchdogTerminationWrapper(
                learned_strat, max_option_steps=args.watchdog_timeout
            )
            strategy_detector_names["learned_watchdog"] = LEARNED_STRATEGY_DETECTOR

    strategy_detectors = {
        name: all_detectors[det_name]
        for name, det_name in strategy_detector_names.items()
    }

    goal_change_config = {
        "change_step_mode": args.goal_change_mode,
        "fixed_change_step": args.goal_change_step,
        "change_step_range": tuple(args.goal_change_range),
        "anchor_fraction": args.anchor_fraction,
        "anchor_window": tuple(args.anchor_window),
        "severity": args.change_severity,
        "decoy_duration": args.decoy_duration,
    }

    results = {
        "flat_rl": {"successes": 0, "steps": [], "items": [], "rewards": [],
                    "change_fired": [], "skip_reason": [],
                    "scheduled_change_step": [], "anchor_distance": [],
                    "intervention_manifest": []}
    }
    if args.include_bfs:
        results[ORACLE_KEY] = {
            "successes": 0, "steps": [], "items": [], "rewards": [],
            "success": [],
            "steps_after_change": [], "stalled": [], "pre_change_waits": [],
            "clairvoyant": [],
            "change_fired": [], "skip_reason": [],
            "scheduled_change_step": [], "anchor_distance": [],
            "intervention_manifest": [],
        }
        # ``oracle_bfs`` is the historical name and is still what
        # run_scientific_benchmark_sweep.py / plot_scientific_benchmark.py read,
        # so it stays as an alias of the same dict.
        results[ORACLE_ALIAS_KEY] = results[ORACLE_KEY]

    for name in strategies:
        results[name] = {"successes": 0, "steps": [], "items": [], "switches": [], "natural": [], "wasted": [], "chatter": [], "rewards": [],
                         "change_fired": [], "skip_reason": [],
                         "scheduled_change_step": [], "anchor_distance": [],
                         "intervention_manifest": []}

    # Per-strategy episode diagnostics (detection / decision timing) and the
    # step-level detector scores used for the ROC/PR curves.
    episode_diagnostics: Dict[str, List[dict]] = {name: [] for name in strategies}
    roc_step_records: List[dict] = []

    timing_label = {
        "fixed": f"Step={args.goal_change_step}",
        "random": f"Random [{args.goal_change_range[0]}-{args.goal_change_range[1]}]",
        "anchored": f"Anchored (fraction {args.anchor_fraction:g} of d0)",
        "anchored_random": (
            f"Anchored random [{args.anchor_window[0]:g}-{args.anchor_window[1]:g}] of d0"
        ),
        "progress_conditioned": "Progress-Conditioned",
    }[args.goal_change_mode]
    oracle_label = (
        "Oracle (exact)" if args.oracle == "exact" else "Oracle (greedy nearest)"
    )
    flat_label = (
        "Reactive navigation (nearest outstanding)" if args.flat_target == "nearest"
        else "Fixed-first reactive navigation"
    )

    print("=" * 115)
    print(f"RUNNING MATCHED MULTI-ITEM BENCHMARK ({args.num_episodes} Episodes | Severity={args.change_severity.upper()} | Timing={timing_label})")
    print(
        f"  * Environment: {num_keys} keys ({', '.join(goal_colors)}), "
        f"{args.key_placement} placement, order length {args.order_length}"
    )
    if args.include_bfs:
        print(f"  * Including the {oracle_label} benchmark ceiling (--include_bfs)")
    print(f"  * Reactive navigation target: {args.flat_target} outstanding item")
    print("=" * 115)

    for ep in range(args.num_episodes):
        ep_seed = args.seed + ep

        # Optional: Evaluate BFS Oracle on this seed
        if args.include_bfs:
            env = MultiItemEnv(
                grid_size=args.grid_size,
                layout=args.layout,
                num_keys=num_keys,
                key_placement=args.key_placement,
                order_length=args.order_length,
                max_steps=args.max_steps,
                goal_change_config=goal_change_config,
                seed=ep_seed,
            )
            (
                b_succ, b_steps, b_items, b_rew, b_after, b_stalled,
                b_waits, b_clair,
            ) = run_bfs_oracle_episode(
                env, args.max_steps, mode=args.oracle,
                clairvoyance=args.oracle_clairvoyance,
            )
            results[ORACLE_KEY]["successes"] += int(b_succ)
            results[ORACLE_KEY]["success"].append(bool(b_succ))
            results[ORACLE_KEY]["steps"].append(b_steps)
            results[ORACLE_KEY]["items"].append(b_items)
            results[ORACLE_KEY]["rewards"].append(b_rew)
            results[ORACLE_KEY]["steps_after_change"].append(b_after)
            results[ORACLE_KEY]["stalled"].append(b_stalled)
            results[ORACLE_KEY]["pre_change_waits"].append(b_waits)
            results[ORACLE_KEY]["clairvoyant"].append(bool(b_clair))
            _record_exposure(results[ORACLE_KEY], env)

        # 1. Evaluate the reactive goal-conditioned baseline on this seed
        # Every controller starts from the same episode-specific tie-breaking
        # stream.  A shared mutable stream makes results depend on strategy
        # ordering and can make mathematically identical policies diverge.
        primitive_agent.set_tie_breaking(args.tie_margin, seed=ep_seed)
        env = MultiItemEnv(
            grid_size=args.grid_size,
            layout=args.layout,
            num_keys=num_keys,
            key_placement=args.key_placement,
            order_length=args.order_length,
            max_steps=args.max_steps,
            goal_change_config=goal_change_config,
            seed=ep_seed,
        )
        f_succ, f_steps, f_items, f_rew = run_reactive_navigation_episode(
            env, primitive_agent, args.max_steps, target_mode=args.flat_target
        )
        results["flat_rl"]["successes"] += int(f_succ)
        results["flat_rl"]["steps"].append(f_steps)
        results["flat_rl"]["items"].append(f_items)
        results["flat_rl"]["rewards"].append(f_rew)
        _record_exposure(results["flat_rl"], env)

        # 2. Evaluate all HRL strategies on the EXACT SAME seed
        for strat_name, strat_obj in strategies.items():
            primitive_agent.set_tie_breaking(args.tie_margin, seed=ep_seed)
            env = MultiItemEnv(
                grid_size=args.grid_size,
                layout=args.layout,
                num_keys=num_keys,
                key_placement=args.key_placement,
                order_length=args.order_length,
                max_steps=args.max_steps,
                goal_change_config=goal_change_config,
                seed=ep_seed,
            )
            outcome = run_hrl_episode(
                env=env,
                meta_policy=meta_policy,
                options_dict=options_dict,
                termination_strategy=strat_obj,
                max_steps=args.max_steps,
                goal_colors=goal_colors,
                signal_detector=strategy_detectors[strat_name],
                diagnostic_detectors=diagnostic_detectors,
                taus=taus,
                collect_step_records=(
                    args.detector_diagnostics and strat_name == args.roc_strategy
                ),
                episode_id=ep,
            )
            results[strat_name]["successes"] += int(outcome["success"])
            results[strat_name]["steps"].append(outcome["steps"])
            results[strat_name]["items"].append(outcome["items"])
            results[strat_name]["switches"].append(outcome["switches"])
            results[strat_name]["natural"].append(outcome["natural_completions"])
            results[strat_name]["wasted"].append(outcome["wasted_steps"])
            results[strat_name]["chatter"].append(outcome["chatter"])
            results[strat_name]["rewards"].append(outcome["reward"])
            _record_exposure(results[strat_name], env)
            episode_diagnostics[strat_name].append({
                "episode": ep,
                "change_step": outcome["change_step"],
                "change_severity": outcome["change_severity"],
                "detection_step": outcome["detection_step"],
                "decision_step": outcome["decision_step"],
                "events": outcome["events"],
            })
            roc_step_records.extend(outcome["step_records"])

        if (ep + 1) % 50 == 0 or ep + 1 == args.num_episodes:
            print(f"Progress: {ep + 1}/{args.num_episodes} paired episodes completed...")

    # Compute rich stats
    computed_stats = {}
    if args.include_bfs and ORACLE_KEY in results:
        b_stats = compute_distributional_stats(
            ep_steps=results[ORACLE_KEY]["steps"],
            ep_items=results[ORACLE_KEY]["items"],
            ep_switches=None,
            ep_chatter=None,
            ep_rewards=results[ORACLE_KEY]["rewards"],
            max_steps=args.max_steps,
        )
        b_stats["success_rate"] = results[ORACLE_KEY]["successes"] / args.num_episodes
        b_stats["oracle_steps_after_change_mean"] = float(
            np.mean(results[ORACLE_KEY]["steps_after_change"])
        )
        b_stats["oracle_stalled_steps_total"] = int(
            sum(results[ORACLE_KEY]["stalled"])
        )
        b_stats["pre_change_waits_total"] = int(
            sum(results[ORACLE_KEY]["pre_change_waits"])
        )
        b_stats["oracle_mode"] = args.oracle
        b_stats["oracle_clairvoyance"] = args.oracle_clairvoyance
        # Whether any schedule was actually available; progress-conditioned
        # timing has none, so a 'schedule' request silently degrades there. An
        # episode whose severity found no valid replacement has no intervention
        # to know about either, which is why this is not an all-or-nothing flag.
        b_stats["oracle_clairvoyant"] = any(results[ORACLE_KEY]["clairvoyant"])
        b_stats["oracle_clairvoyant_episodes"] = int(
            sum(results[ORACLE_KEY]["clairvoyant"])
        )
        computed_stats[ORACLE_KEY] = b_stats
        computed_stats[ORACLE_ALIAS_KEY] = b_stats

    f_stats = compute_distributional_stats(
        ep_steps=results["flat_rl"]["steps"],
        ep_items=results["flat_rl"]["items"],
        ep_switches=None,
        ep_chatter=None,
        ep_rewards=results["flat_rl"]["rewards"],
        max_steps=args.max_steps,
    )
    f_stats["success_rate"] = results["flat_rl"]["successes"] / args.num_episodes
    computed_stats["flat_rl"] = f_stats

    for name in strategies:
        h_stats = compute_distributional_stats(
            ep_steps=results[name]["steps"],
            ep_items=results[name]["items"],
            ep_switches=results[name]["switches"],
            ep_chatter=results[name]["chatter"],
            ep_rewards=results[name]["rewards"],
            max_steps=args.max_steps,
            ep_natural=results[name]["natural"],
            ep_wasted=results[name]["wasted"],
            ep_oracle_after_change=(
                results[ORACLE_KEY]["steps_after_change"]
                if args.include_bfs and ORACLE_KEY in results else None
            ),
        )
        h_stats["success_rate"] = results[name]["successes"] / args.num_episodes
        h_stats["signal_detector"] = strategy_detector_names[name]

        # Detection (Student 1) vs decision (Student 2) diagnostics.
        h_stats["diagnostics"] = compute_diagnostics(
            episode_diagnostics[name], detector_names, taus
        )

        # Signed regret in primitive agent actions against the paired action
        # oracle (same seeds, same layout, decoys ignored).  It is *not*
        # clamped at zero: a negative value means the agent finished an
        # episode in fewer actions than the ceiling, which can only happen if
        # the ceiling is not actually optimal, so it is a diagnostic rather
        # than something to hide.
        if args.include_bfs and ORACLE_KEY in results:
            eligible = _regret_eligibility(
                results[name], results[ORACLE_KEY],
                oracle_mode=args.oracle,
                goal_change_mode=args.goal_change_mode,
                change_severity=args.change_severity,
            )
            _record_regret(
                h_stats, results[name], results[ORACLE_KEY]["steps"], eligible
            )
        computed_stats[name] = h_stats

    if args.include_bfs and ORACLE_KEY in results:
        for baseline in ("flat_rl", ORACLE_KEY):
            eligible = _regret_eligibility(
                results[baseline], results[ORACLE_KEY],
                oracle_mode=args.oracle,
                goal_change_mode=args.goal_change_mode,
                change_severity=args.change_severity,
            )
            _record_regret(
                computed_stats[baseline], results[baseline],
                results[ORACLE_KEY]["steps"], eligible,
            )

    # ROC / PR curves for the four detectors from the reference trajectory
    roc_payload = None
    if args.detector_diagnostics and roc_step_records:
        curves = compute_detector_curves(
            roc_step_records, detectors=detector_names,
            bootstrap_resamples=args.roc_bootstraps, bootstrap_seed=args.seed,
        )
        event_records = aggregate_event_scores(
            roc_step_records, detectors=detector_names
        )
        event_curves = compute_detector_curves(
            event_records, detectors=detector_names,
            bootstrap_resamples=args.roc_bootstraps, bootstrap_seed=args.seed,
        )
        roc_payload = {
            "reference_strategy": args.roc_strategy,
            "primary_unit": "change_event",
            "event_score_rule": "first_observable_post_change_step",
            "label_rule": (
                "option validity against the true objective; positives are "
                "post-change steps whose running option no longer serves it"
            ),
            "auprc_definition": AUPRC_DEFINITION,
            "num_steps": len(roc_step_records),
            "num_events": len(event_records),
            "auc": normalize_auc(summarize_auc(curves)),
            "curves": curves_to_dict(curves),
            "event_level": {
                "unit": "change_event",
                "num_observations": len(event_records),
                "auc": normalize_auc(summarize_auc(event_curves)),
                "curves": curves_to_dict(event_curves),
            },
            "primary_auc": normalize_auc(summarize_auc(event_curves)),
        }

    def _pct(value: float) -> str:
        return f"{value:.1%}"

    def _mean_std(value: Tuple[float, float]) -> str:
        return f"{value[0]:.2f} ± {value[1]:.2f}"

    # Print Summary Table
    main_columns: List[Column] = [
        ("Agent / Strategy", 44, str),
        ("Success", 8, lambda v: f"{v:>7.1%}"),
        ("P50 (Med)", 9, lambda v: f"{v:>9.1f}"),
        ("P95", 6, lambda v: f"{v:>6.0f}"),
        ("P99", 6, lambda v: f"{v:>6.0f}"),
        ("Mean ± Std", 16, lambda v: f"{v[0]:6.1f} ± {v[1]:<6.1f}"),
        ("Timeouts", 8, lambda v: f"{v:>8.1%}"),
        ("Switches", 8, lambda v: f"{v:>8.1f}"),
        ("Natural", 8, lambda v: f"{v:>8.1f}"),
        ("TotTerm", 8, lambda v: f"{v:>8.1f}"),
        ("Chatter", 8, lambda v: f"{v:>8.1f}"),
        ("Wasted (mean ± std)", 19, lambda v: f"{v[0]:8.1f} ± {v[1]:<8.1f}"),
        ("Net Ret(zeta=2)", 15, lambda v: f"{v:>15.2f}"),
    ]

    def _main_row(label: str, st: dict) -> List[Any]:
        wasted = (
            None if st.get("wasted_steps_mean") is None
            else (st["wasted_steps_mean"], st["wasted_steps_std"])
        )
        return [
            label, st["success_rate"], st["p50_steps"], st["p95_steps"],
            st["p99_steps"], (st["mean_steps"], st["std_steps"]),
            st["timeout_rate"], st["mean_switches"],
            st["mean_natural_completions"], st["mean_total_terminations"],
            st["mean_chattering"], wasted, st["net_return"]["zeta_2.0"],
        ]

    print("\n" + "=" * 125)
    print(f"MULTI-ITEM BENCHMARK RESULTS ({args.num_episodes} Paired Episodes | Severity: {args.change_severity} | Timing: {timing_label})")
    print("=" * 125)
    header = format_row(main_columns)
    print(header)
    print("-" * len(header))

    # Action oracle line if requested
    if args.include_bfs and ORACLE_KEY in computed_stats:
        print(format_row(
            main_columns, _main_row(oracle_label, computed_stats[ORACLE_KEY])
        ))
        o_stats = computed_stats[ORACLE_KEY]
        print(
            "  Oracle no-op steps forced by an unlabellable state: "
            f"{o_stats['oracle_stalled_steps_total']}"
        )
        print(
            f"  Oracle clairvoyance: {o_stats['oracle_clairvoyance']} "
            f"(schedule available in {o_stats['oracle_clairvoyant_episodes']}/"
            f"{args.num_episodes} episodes); pre_change_waits_total: "
            f"{o_stats['pre_change_waits_total']}"
        )
        print("-" * len(header))

    # Reactive-navigation baseline line
    print(format_row(
        main_columns, _main_row(flat_label, computed_stats["flat_rl"])
    ))
    print("-" * len(header))

    for name in strategies:
        print(format_row(
            main_columns, _main_row(f"HRL [{name}]", computed_stats[name])
        ))

    print("=" * 125)

    # ---- Severity name vs option validity ----------------------------------
    ref_strategy = (
        args.roc_strategy if args.roc_strategy in strategies
        else next(iter(strategies), None)
    )
    if ref_strategy is not None:
        xt = computed_stats[ref_strategy]["diagnostics"]["severity_validity_crosstab"]
        print(
            "\nSEVERITY NAME vs OPTION VALIDITY — how often the generator's label "
            "and the running option's actual fate disagree "
            f"(on the '{ref_strategy}' trajectory; which option is running "
            "depends on the strategy)"
        )
        cross_columns: List[Column] = [
            ("Severity", 14, str),
            ("Events", 8, str),
            ("Invalidated the option", 22, str),
            ("Left the option valid", 21, str),
        ]
        print(format_row(cross_columns))
        print(format_row(cross_columns, [
            "conflicting", xt["conflicting_invalidating"] + xt["conflicting_not_invalidating"],
            xt["conflicting_invalidating"], xt["conflicting_not_invalidating"],
        ]))
        print(format_row(cross_columns, [
            "compatible", xt["compatible_invalidating"] + xt["compatible_not_invalidating"],
            xt["compatible_invalidating"], xt["compatible_not_invalidating"],
        ]))
        decoy_events = xt["num_events"] - (
            xt["conflicting_invalidating"] + xt["conflicting_not_invalidating"]
            + xt["compatible_invalidating"] + xt["compatible_not_invalidating"]
        )
        print(format_row(cross_columns, [
            "decoy", decoy_events, xt["decoy_invalidating"],
            decoy_events - xt["decoy_invalidating"],
        ]))
        print(
            f"  Decoy announcements that removed the pursued item from the "
            f"ANNOUNCED order: {xt['decoy_announced_invalidating']} "
            "(none of them change what is rewarded)"
        )

    # ---- Decision (Student 2) table: one row per termination strategy -------
    print(
        "\nDECISION (beta) DIAGNOSTICS — strategy-triggered switches after a change. "
        "Primary rates are per change EVENT, positive = the event invalidated the "
        "running option; the severity-name view is beside it."
    )
    decision_columns: List[Column] = [
        ("Strategy", 40, str),
        ("Signal", 14, str),
        ("FP (validity)", 13, _pct),
        ("TP (validity)", 13, _pct),
        ("FP (severity)", 13, _pct),
        ("TP (severity)", 13, _pct),
        ("Decision delay (mean ± std)", 28, _mean_std),
        ("Switches/ep", 11, lambda v: f"{v:.2f}"),
        ("Natural/ep", 11, lambda v: f"{v:.2f}"),
        ("TotTerm/ep", 11, lambda v: f"{v:.2f}"),
    ]
    dec_header = format_row(decision_columns)
    print(dec_header)
    print("-" * len(dec_header))
    for name in strategies:
        st = computed_stats[name]
        d = st["diagnostics"]
        dm, ds = d["decision_delay_mean"], d["decision_delay_std"]
        print(format_row(decision_columns, [
            name,
            strategy_detector_names[name],
            d["decision_false_positive_rate"],
            d["decision_true_positive_rate"],
            d["decision_false_positive_rate_by_severity"],
            d["decision_true_positive_rate_by_severity"],
            None if dm is None else (dm, ds),
            st["mean_switches"],
            st["mean_natural_completions"],
            st["mean_total_terminations"],
        ]))

    # ---- Detection (Student 1) table: one row per detector x tau ------------
    if args.detector_diagnostics:
        ref = args.roc_strategy if args.roc_strategy in strategies else next(iter(strategies))
        print(
            f"\nDETECTION (M) DIAGNOSTICS — measured on the '{ref}' trajectory, "
            "where the option persists after the change"
        )
        detection_columns: List[Column] = [
            ("Detector", 16, str),
            ("tau", 6, lambda v: f"{v:<6.2f}"),
            ("FP (validity)", 13, _pct),
            ("TP (validity)", 13, _pct),
            ("FP (severity)", 13, _pct),
            ("TP (severity)", 13, _pct),
            ("Detection delay (mean ± std)", 28, _mean_std),
        ]
        det_header = format_row(detection_columns)
        print(det_header)
        print("-" * len(det_header))
        ref_diag = computed_stats[ref]["diagnostics"]
        for det_name in detector_names:
            for tau in taus:
                s = ref_diag["detection"][det_name][f"tau_{tau:g}"]
                sev = ref_diag["detection_by_severity"][det_name][f"tau_{tau:g}"]
                dm, ds = s["detection_delay_mean"], s["detection_delay_std"]
                print(format_row(detection_columns, [
                    det_name, tau,
                    s["detection_false_positive_rate"],
                    s["detection_true_positive_rate"],
                    sev["detection_false_positive_rate"],
                    sev["detection_true_positive_rate"],
                    None if dm is None else (dm, ds),
                ]))
        ev = ref_diag
        print(
            f"  Events: {ev['num_events']} total, "
            f"{ev['num_invalidating_events']} invalidated the running option "
            f"(positives), {ev['num_non_invalidating_events']} did not (negatives)."
        )

        if roc_payload:
            print(
                "\nDETECTOR ROC / PR — step level (correlated within an episode) "
                "vs event level (one observation per change). CIs are "
                f"episode-clustered bootstraps ({args.roc_bootstraps} resamples) "
                "of the rank AUROC."
            )
            roc_columns: List[Column] = [
                ("Detector", 16, str),
                ("Unit", 6, str),
                ("AUROC (rank)", 12, lambda v: f"{v:<12.3f}"),
                ("AUROC 95% CI", 18, lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]"),
                ("AUROC (tau grid)", 16, lambda v: f"{v:<16.3f}"),
                ("AUPRC", 8, lambda v: f"{v:<8.3f}"),
                ("AP", 8, lambda v: f"{v:<8.3f}"),
                ("#pos", 8, str),
                ("#neg", 8, str),
            ]
            print(format_row(roc_columns))

            def _roc_row(det_name: str, unit: str, auc: Dict[str, Any]) -> List[Any]:
                ci = auc.get("auroc_ci") or {}
                ci_pair = (
                    None if ci.get("ci_lower") is None
                    else (ci["ci_lower"], ci["ci_upper"])
                )
                return [
                    det_name, unit, auc.get("auroc_rank"), ci_pair, auc["auroc"],
                    auc["auprc"], auc.get("average_precision"),
                    auc["num_positive"], auc["num_negative"],
                ]

            for det_name in sorted(roc_payload["auc"]):
                print(format_row(roc_columns, _roc_row(
                    det_name, "event", roc_payload["event_level"]["auc"][det_name]
                )))
                print(format_row(roc_columns, _roc_row(
                    det_name, "step", roc_payload["auc"][det_name]
                )))
            print(f"  AUPRC definition: {AUPRC_DEFINITION}")
            if any(a["auroc"] is None for a in roc_payload["auc"].values()):
                print(
                    "  AUROC/AUPRC are N/A here: this condition's labelled steps "
                    "carry only one class. The sweep pools severities per timing "
                    "mode to get a defined curve."
                )

    # Exposure: how many episodes actually contained the order change, per
    # controller.  Skipped episodes are no-change episodes; the paired tests in
    # the sweep need this to know what they are comparing.
    for agent_key, series in results.items():
        if agent_key == ORACLE_ALIAS_KEY or agent_key not in computed_stats:
            continue
        computed_stats[agent_key]["exposure"] = _exposure_summary(
            series["change_fired"], series["skip_reason"],
            series.get("scheduled_change_step"), series.get("anchor_distance"),
        )
    skip_reasons_seen = sorted({
        r for series in results.values() for f, r in zip(series["change_fired"], series["skip_reason"]) if not f
    }, key=lambda r: r or "")
    print("\nEXPOSURE — episodes in which the order change actually fired, per controller")
    exposure_columns: List[Column] = [
        ("Agent / Strategy", 40, str),
        ("Changed / total", 16, lambda v: f"{v[0]:>4d} / {v[1]:<4d}"),
    ] + [
        ((reason or "not_triggered"), max(14, len(reason or "not_triggered")), lambda v: f"{v:>4d}")
        for reason in skip_reasons_seen
    ]
    print(format_row(exposure_columns))
    exposure_rows = ([ORACLE_KEY] if args.include_bfs else []) + ["flat_rl"] + list(strategies)
    for name in exposure_rows:
        exp = computed_stats[name]["exposure"]
        print(format_row(exposure_columns, [
            oracle_label if name == ORACLE_KEY else name,
            (exp["episodes_with_change"], exp["episodes"]),
        ] + [exp["skipped"].get(reason or "not_triggered", 0) for reason in skip_reasons_seen]))
    if not skip_reasons_seen:
        print("  (the change fired in every episode for every controller)")
    ref_exposure = computed_stats[
        ORACLE_KEY if args.include_bfs else "flat_rl"
    ]["exposure"]
    if ref_exposure.get("scheduled_change_step_mean") is not None:
        print(
            "  Scheduled change step (mean): "
            f"{ref_exposure['scheduled_change_step_mean']:.2f}"
            + (
                f"; anchor distance d0 (mean): "
                f"{ref_exposure['anchor_distance_mean']:.2f}"
                if ref_exposure.get("anchor_distance_mean") is not None else ""
            )
        )

    if args.include_bfs:
        print(
            f"\nSIGNED REGRET vs the paired {oracle_label} "
            "(primitive actions; agent - oracle, not clamped)"
        )
        regret_columns: List[Column] = [
            ("Agent / Strategy", 40, str),
            ("Mean ± Std", 18, lambda v: f"{v[0]:7.2f} ± {v[1]:<8.2f}"),
            ("95% CI", 22, lambda v: f"[{v[0]:7.2f}, {v[1]:7.2f}]"),
            ("Neg. episodes", 13, lambda v: f"{v[0]:>4d} (min {v[1]:d})"),
            ("Eligible", 11, lambda v: f"{v[0]:>4d}/{v[1]:<4d}"),
            ("Wasted/oracle-after", 19, lambda v: f"{v:>19.3f}"),
        ]
        print(format_row(regret_columns))
        total_negative = 0
        for name in ["flat_rl"] + list(strategies):
            st = computed_stats[name]
            if "regret_mean" not in st:
                continue
            ci = st["regret_ci"]
            total_negative += st["regret_negative"]
            has_regret = st.get("regret_eligible_episodes", 0) > 0
            print(format_row(regret_columns, [
                name,
                (st["regret_mean"], st["regret_std"]) if has_regret else None,
                (ci["ci_lower"], ci["ci_upper"]) if has_regret else None,
                (st["regret_negative"], st["regret_min"]) if has_regret else None,
                (
                    st.get("regret_eligible_episodes", 0),
                    st.get("regret_eligible_episodes", 0)
                    + st.get("regret_excluded_episodes", 0),
                ),
                st.get("wasted_steps_ratio"),
            ]))
        if total_negative:
            print(
                f"  {total_negative} agent-episodes beat the ceiling. Against an "
                "exact oracle that is impossible, so it means the ceiling is not "
                "optimal on those seeds (or the episodes were not paired)."
            )
    print("=" * 125)

    # Save to output_dir
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_data = {
        "num_episodes": args.num_episodes,
        "tie_margin": args.tie_margin,
        "grid_size": args.grid_size,
        "layout": args.layout,
        "num_keys": num_keys,
        "key_placement": args.key_placement,
        "goal_colors": list(goal_colors),
        "order_length": args.order_length,
        "change_severity": args.change_severity,
        "goal_change_mode": args.goal_change_mode,
        "goal_change_step": args.goal_change_step,
        "goal_change_range": args.goal_change_range,
        "anchor_fraction": args.anchor_fraction,
        "anchor_window": list(args.anchor_window),
        "timing_label": timing_label,
        "include_bfs": args.include_bfs,
        "oracle_mode": args.oracle,
        "oracle_label": oracle_label,
        "oracle_clairvoyance": args.oracle_clairvoyance,
        "oracle_clairvoyance_definition": (
            "'schedule' plans the ceiling controller over the rewarded order the "
            "episode ends with, which anchored timing with "
            "selection_reference=initial_agent fixes at reset and guarantees to "
            "deliver; the replacement is not rewarded before the scheduled step, "
            "so the plan is the release-constrained optimum and any waits it "
            "contains are counted in pre_change_waits. 'none' plans over the "
            "current rewarded order at every step. Fixed, random and "
            "progress-conditioned timing run as 'none': their change can be "
            "skipped for a controller that collected the planned item first, so "
            "an oracle told about it would not be a ceiling. --oracle greedy is "
            "never clairvoyant"
        ),
        "flat_target": args.flat_target,
        "flat_label": flat_label,
        "baseline_semantics": {
            "canonical_name": "reactive_goal_conditioned_navigation",
            "legacy_result_key": "flat_rl",
            "is_flat_compound_task_policy": False,
            "description": (
                "One-step controller that selects an outstanding item by the "
                "configured target rule and executes the shared goal-conditioned "
                "primitive DQN; it is not a learned flat policy over the "
                "remaining-item set."
            ),
        },
        "regret_definition": (
            "signed: agent primitive actions minus the paired oracle's, never "
            "clamped at zero; emitted only for successful exact-oracle episodes "
            "whose rewarded task is static or whose non-decoy intervention is "
            "a matched binding anchored schedule"
        ),
        "mismatch_types": list(signal_types),
        "strategy_detectors": strategy_detector_names,
        "mismatch_thresholds": list(taus),
        "roc_strategy": args.roc_strategy,
        "switching_frequency_definition": (
            "strategy-triggered terminations only; natural option completion "
            "breaks the inner loop before beta is consulted"
        ),
        "wasted_steps_definition": (
            "primitive actions selected after the change while the executing "
            "option's target was absent from true_unfulfilled_order; the ratio "
            "divides by the paired oracle's post-change primitive actions"
        ),
        "exposure_definition": (
            "per controller: episodes in which the planned order change fired, "
            "and counts of skip reasons for the rest (planned_item_already_collected: "
            "this controller collected the item before the trigger; no_*_candidate: "
            "no unused item met the severity's detour rule, identical for every "
            "controller on that seed). Skipped episodes contain no change"
        ),
        "metrics": computed_stats,
        "detector_roc": roc_payload,
        "raw_series": {
            "flat_rl": {
                "steps": results["flat_rl"]["steps"],
                "items": results["flat_rl"]["items"],
                "rewards": results["flat_rl"]["rewards"],
                "change_fired": results["flat_rl"]["change_fired"],
                "skip_reason": results["flat_rl"]["skip_reason"],
                "intervention_manifest": results["flat_rl"]["intervention_manifest"],
                **({"regret": results["flat_rl"]["regret"]} if "regret" in results["flat_rl"] else {}),
            },
            **{
                k: {
                    "steps": results[k]["steps"],
                    "items": results[k]["items"],
                    "switches": results[k]["switches"],
                    "natural_completions": results[k]["natural"],
                    "wasted_steps": results[k]["wasted"],
                    "chatter": results[k]["chatter"],
                    "rewards": results[k]["rewards"],
                    "change_fired": results[k]["change_fired"],
                    "skip_reason": results[k]["skip_reason"],
                    "intervention_manifest": results[k]["intervention_manifest"],
                    **({"regret": results[k]["regret"]} if "regret" in results[k] else {}),
                }
                for k in strategies
            }
        },
        "label_definition": (
            "detection/decision positives are change events that invalidated "
            "the option running when they fired (its target no longer serves "
            "the true objective); a decoy never invalidates, since it changes "
            "only the announced objective. The severity-name accounting the "
            "benchmark used to report is kept under *_by_severity."
        ),
        "episode_diagnostics": {
            k: [
                {
                    **ep,
                    # JSON object keys must be strings.
                    "detection_step": {
                        det: {f"tau_{tau:g}": step for tau, step in per_tau.items()}
                        for det, per_tau in ep["detection_step"].items()
                    },
                    "events": [
                        {
                            **event,
                            **{
                                key: {
                                    det: {
                                        f"tau_{tau:g}": step
                                        for tau, step in per_tau.items()
                                    }
                                    for det, per_tau in event[key].items()
                                }
                                for key in (
                                    "detection_step", "detection_step_while_valid",
                                )
                            },
                        }
                        for event in ep.get("events", [])
                    ],
                }
                for ep in eps
            ]
            for k, eps in episode_diagnostics.items()
        },
    }
    if args.include_bfs and ORACLE_KEY in results:
        oracle_series = {
            "steps": results[ORACLE_KEY]["steps"],
            "items": results[ORACLE_KEY]["items"],
            "rewards": results[ORACLE_KEY]["rewards"],
            "steps_after_change": results[ORACLE_KEY]["steps_after_change"],
            "stalled_steps": results[ORACLE_KEY]["stalled"],
            "pre_change_waits": results[ORACLE_KEY]["pre_change_waits"],
            "success": results[ORACLE_KEY]["success"],
            "clairvoyant": results[ORACLE_KEY]["clairvoyant"],
            "change_fired": results[ORACLE_KEY]["change_fired"],
            "skip_reason": results[ORACLE_KEY]["skip_reason"],
            "intervention_manifest": results[ORACLE_KEY]["intervention_manifest"],
            "scheduled_change_step": results[ORACLE_KEY]["scheduled_change_step"],
            "oracle_mode": args.oracle,
            "oracle_clairvoyance": args.oracle_clairvoyance,
            **({"regret": results[ORACLE_KEY]["regret"]} if "regret" in results[ORACLE_KEY] else {}),
        }
        summary_data["raw_series"][ORACLE_KEY] = oracle_series
        # Legacy alias: run_scientific_benchmark_sweep.py and
        # plot_scientific_benchmark.py both key off ``oracle_bfs``.
        summary_data["raw_series"][ORACLE_ALIAS_KEY] = oracle_series

    reference_manifests = results["flat_rl"]["intervention_manifest"]
    compared_series = [
        series for key, series in results.items() if key != ORACLE_ALIAS_KEY
    ]
    agreement = [
        all(series["intervention_manifest"][ep] == manifest for series in compared_series)
        for ep, manifest in enumerate(reference_manifests)
    ]
    if not all(agreement):
        bad = [index for index, matched in enumerate(agreement) if not matched]
        raise RuntimeError(
            "Matched benchmark produced controller-dependent reset manifests "
            f"for episode(s) {bad}. Refusing to save contaminated metrics."
        )
    summary_data["intervention_manifest"] = {
        "unit": "episode",
        "reference_controller": "reactive_goal_conditioned_navigation",
        "manifests": reference_manifests,
        "all_controller_manifests_equal": all(agreement),
        "per_episode_controller_agreement": agreement,
    }
    summary_data["provenance"] = build_run_provenance(
        repo_root=Path(__file__).resolve().parent.parent,
        config=vars(args),
        checkpoints={
            "primitive": args.dqn_checkpoint,
            "meta_policy": args.meta_checkpoint,
            "learned_termination": args.learned_checkpoint,
        },
        device=args.device,
    )

    fname = f"multi_item_benchmark_{args.change_severity}_{args.goal_change_mode}.json"
    legacy_fname = f"multi_item_benchmark_{args.change_severity}.json"
    with open(out_path / fname, "w") as fp:
        json.dump(summary_data, fp, indent=2)
    with open(out_path / legacy_fname, "w") as fp:
        json.dump(summary_data, fp, indent=2)
    print(f"Saved benchmark results and raw episode series to {out_path}/{fname}")

    if roc_payload is not None:
        with open(out_path / "roc_data.json", "w") as fp:
            json.dump(roc_payload, fp, indent=2)

        # Compact step log. A single condition runs one severity, so its own
        # ROC has only one class; the scientific sweep pools these files across
        # severities to get a curve with both positives and negatives.
        with open(out_path / "detector_steps.jsonl", "w") as fp:
            for rec in roc_step_records:
                fp.write(json.dumps({
                    # Globally unique so pooling several conditions keeps the
                    # episode clusters (and the per-event windows) apart.
                    "episode": (
                        f"{args.change_severity}/{args.goal_change_mode}/"
                        f"{rec['episode']}"
                    ),
                    "episode_index": rec["episode"],
                    "step": rec["step"],
                    "event_index": rec["event_index"],
                    "severity": rec["severity"],
                    "is_decoy": rec["is_decoy"],
                    "detour": rec["detour"],
                    "after_change": rec["after_change"],
                    "option_is_obsolete": rec["option_is_obsolete"],
                    "option_invalidated_true": rec["option_invalidated_true"],
                    "option_invalidated_announced": rec["option_invalidated_announced"],
                    "scores": {k: round(v, 4) for k, v in rec["scores"].items()},
                }) + "\n")
        try:
            import matplotlib
            matplotlib.use("Agg")
            from hrl_termination.logging.plotting import plot_pr_curves, plot_roc_curves
            event_records = aggregate_event_scores(
                roc_step_records, detectors=detector_names
            )
            curves = compute_detector_curves(event_records, detectors=detector_names)
            plot_roc_curves(
                curves, str(out_path / "roc_curves.png"),
                title=f"Event-onset Detector ROC — {args.change_severity} / {timing_label}",
            )
            plot_pr_curves(
                curves, str(out_path / "pr_curves.png"),
                title=f"Event-onset Detector PR — {args.change_severity} / {timing_label}",
            )
            print(f"Saved detector ROC/PR curves to {out_path}/roc_curves.png")
        except Exception as exc:  # plotting must never fail the benchmark
            print(f"Could not render ROC/PR figures: {exc}")


if __name__ == "__main__":
    main()
