"""
Clairvoyant action-level oracle for the single-goal (DynamicGoalEnv) track.

Why this exists
---------------
:class:`~hrl_termination.oracle.bfs_oracle.BFSOracle` counts *grid cells*, while
the agent is charged for *primitive MiniGrid actions* (turn left / turn right /
forward / pick up).  Subtracting one from the other made ``regret =
agent_steps − oracle_steps`` a mix of units and systematically overstated
regret by roughly one action per direction change.  This module instead rolls
out an oracle policy inside a freshly constructed, identically seeded
``DynamicGoalEnv`` and counts the primitive actions it actually spends, so
regret is a like-for-like difference.

Optimality model
----------------
At every step the oracle executes the first action returned by
:meth:`~hrl_termination.agents.shaping.ActionDistanceOracle.optimal_actions` for
the *effective* goal, i.e. it replans instantly and for free — exactly the
"terminates and replans at t* with zero deliberation cost" baseline of the
proposal (§9.2).

Clairvoyance about decoys
-------------------------
A decoy is a *false announcement*: it changes ``DynamicGoalEnv.current_goal``,
what the agent observes, but never ``true_goal``, what the environment rewards.
An oracle that chased the announcement would spend steps on a key that pays
nothing, so it would not be an upper bound on achievable behaviour.  The
clairvoyant oracle therefore pursues ``true_goal`` throughout, and because a
pickup of the true key is rewarded at every step of the decoy window, it never
has to wait for the revert.

Clairvoyance about a scheduled change
-------------------------------------
Under ``anchored`` / ``anchored_random`` timing with
``selection_reference="initial_agent"`` the generator fixes the whole
intervention at reset: the step it fires on and the goal it moves to. Pursuing
the original goal until then would spend actions on a key that stops paying, so
the oracle heads for the *post-change* goal from the first step. That key is not
rewarded before the change fires, so a pickup of it would earn the wrong-key
penalty rather than ending the episode; on those steps the oracle stands still
(MiniGrid's ``done`` action is a no-op) and the wait is reported in
``pre_change_waits``. A decoy never moves the rewarded goal, so nothing changes
there.

Known limitation
----------------
Under ``progress_conditioned`` trigger timing the generator fires as a function
of the acting agent's own trajectory, so the oracle's rollout determines *when*
its own goal change happens; its change step need not equal the evaluated
agent's.  Because compatible/conflicting severity is now chosen by the detour a
candidate key imposes from the position the change fires at, a different firing
step can also mean a different new goal colour unless
``selection_reference="initial_agent"`` pins the reference to the reset
position.  Regret is then measured against "the best an instantly-replanning
agent could have done in its own episode", not against a step-for-step matched
schedule.  Fixed-step and uniform-random timing are matched exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from hrl_termination.agents.shaping import ActionDistanceOracle
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv
from hrl_termination.envs.goal_change_generator import ANCHORED_MODES

# MiniGrid's ``done`` action is a no-op; the oracle uses it to stand still.
WAIT_ACTION = 6
PICKUP_ACTION = 3


@dataclass
class ClairvoyantOracleResult:
    """Primitive-action rollout summary for one oracle episode."""
    total_steps: int
    steps_after_change: int
    change_step: Optional[int]
    success: bool
    final_goal: str
    pre_change_waits: int = 0
    clairvoyant_schedule: bool = False


def _scheduled_final_goal(env: DynamicGoalEnv) -> Optional[str]:
    """The goal the episode ends on, if the generator fixed it at reset.

    ``None`` whenever there is no reset-time schedule to know: unscheduled
    timing, a selection reference that depends on the acting agent, a decoy
    (which never moves the rewarded goal) or a trigger that will find no
    candidate.
    """
    generator = getattr(env, "_goal_generator", None)
    if generator is None or generator.mode not in ANCHORED_MODES:
        return None
    if generator.selection_reference != "initial_agent":
        return None
    if generator.severity.value == "decoy":
        return None
    return generator.planned_new_goal


def _effective_goal(env: DynamicGoalEnv) -> str:
    """The goal the clairvoyant oracle should pursue right now.

    The rewarded objective, which differs from the announced one exactly during
    a decoy window.
    """
    return env.true_goal


def run_clairvoyant_oracle(
    config,
    episode_seed: int,
    goal_change_config: dict,
) -> ClairvoyantOracleResult:
    """Roll out the clairvoyant oracle on one seeded ``DynamicGoalEnv`` episode.

    Parameters
    ----------
    config : ExperimentConfig
        The same configuration the evaluated agent runs under; the oracle builds
        an identical environment so the layout, key placement and goal-change
        schedule match.
    episode_seed : int
        Seed for this episode (identical to the agent's).
    goal_change_config : dict
        Keyword arguments for the ``GoalChangeGenerator``, as assembled by
        :class:`~hrl_termination.experiments.runner.ExperimentRunner`.

    Returns
    -------
    ClairvoyantOracleResult
        ``total_steps`` is in primitive agent actions, directly comparable with
        ``EpisodeRecord.total_steps``.
    """
    env = DynamicGoalEnv(
        grid_size=config.grid_size,
        num_keys=config.num_keys,
        key_positions=config.key_positions,
        layout=config.layout,
        key_placement=config.key_placement,
        max_steps=config.max_steps,
        goal_change_config=goal_change_config,
        seed=episode_seed,
    )
    try:
        obs, info = env.reset(seed=episode_seed)
        oracles: Dict[str, ActionDistanceOracle] = {}

        scheduled_goal = _scheduled_final_goal(env)
        scheduled_step = (
            env._goal_generator.scheduled_step if scheduled_goal is not None else None
        )
        clairvoyant_schedule = scheduled_goal is not None and scheduled_step is not None

        steps = 0
        pre_change_waits = 0
        first_real_change_step: Optional[int] = None
        success = False
        done = False
        reward = 0.0

        while not done:
            state = env.get_grid_state()
            goal = _effective_goal(env)
            if clairvoyant_schedule and env.step_count < scheduled_step:
                goal = scheduled_goal
            oracle = oracles.get(goal)
            if oracle is None:
                oracle = ActionDistanceOracle(goal)
                oracles[goal] = oracle

            distance = oracle.distance(state)
            if distance is None:
                # No labellable plan (e.g. key gone). Nothing useful left to do.
                break
            if distance == 0:
                success = True
                break

            actions = oracle.optimal_actions(state)
            if not actions:
                break
            action = actions[0]
            if action == PICKUP_ACTION and goal != env.true_goal:
                # The post-change key is not rewarded yet, so taking it would
                # only earn the wrong-key penalty. Waiting keeps the plan.
                action = WAIT_ACTION
                pre_change_waits += 1

            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            done = terminated or truncated

            event = info.get("goal_change_event")
            if event is not None and not event.is_decoy and first_real_change_step is None:
                first_real_change_step = env.step_count

            if terminated and reward > 0:
                success = True

        steps_after_change = (
            max(0, steps - first_real_change_step)
            if first_real_change_step is not None
            else steps
        )
        return ClairvoyantOracleResult(
            total_steps=steps,
            steps_after_change=steps_after_change,
            change_step=first_real_change_step,
            success=success,
            final_goal=env.true_goal,
            pre_change_waits=pre_change_waits,
            clairvoyant_schedule=clairvoyant_schedule,
        )
    finally:
        env.close()
