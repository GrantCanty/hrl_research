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
The goal-change generator pre-schedules its trigger step and, for decoy
severity, the revert step (``GoalChangeGenerator._scheduled_step`` /
``decoy_duration``, with events carrying ``is_decoy``).  A decoy announcement is
therefore *known in advance* to be temporary, and an oracle that chased it would
not be an upper bound on achievable behaviour.  The clairvoyant oracle keeps
pursuing the pre-decoy goal for the whole decoy window.  If it arrives at that
key while the decoy is still active it *waits* (MiniGrid's no-op ``done``
action) rather than picking the key up, because the environment only rewards a
pickup that matches the currently announced goal.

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


# MiniGrid's ``done`` action is a no-op; used to wait out a decoy window.
WAIT_ACTION = 6


@dataclass
class ClairvoyantOracleResult:
    """Primitive-action rollout summary for one oracle episode."""
    total_steps: int
    steps_after_change: int
    change_step: Optional[int]
    success: bool
    final_goal: str


def _effective_goal(env: DynamicGoalEnv) -> str:
    """The goal the clairvoyant oracle should pursue right now.

    Equal to the environment's announced goal, except inside a decoy window,
    where the oracle knows the announcement will be reverted and keeps its
    original objective.
    """
    generator = getattr(env, "_goal_generator", None)
    if generator is not None and getattr(generator, "_decoy_active", False):
        original = getattr(generator, "_decoy_original_goal", None)
        if original is not None:
            return original
    return env.current_goal


def _decoy_active(env: DynamicGoalEnv) -> bool:
    generator = getattr(env, "_goal_generator", None)
    return bool(generator is not None and getattr(generator, "_decoy_active", False))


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
        max_steps=config.max_steps,
        goal_change_config=goal_change_config,
        seed=episode_seed,
    )
    try:
        obs, info = env.reset(seed=episode_seed)
        oracles: Dict[str, ActionDistanceOracle] = {}

        steps = 0
        first_real_change_step: Optional[int] = None
        success = False
        done = False
        reward = 0.0

        while not done:
            state = env.get_grid_state()
            goal = _effective_goal(env)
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

            if distance == 1 and _decoy_active(env):
                # Clairvoyant: the announcement will revert, so wait at the key
                # instead of picking it up under the wrong announced goal.
                action = WAIT_ACTION
            else:
                actions = oracle.optimal_actions(state)
                if not actions:
                    break
                action = actions[0]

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
            final_goal=env.current_goal,
        )
    finally:
        env.close()
