"""Episode-start distribution for the goal-conditioned navigation skill.

The primitive is trained on one target colour at a time but is deployed as a
``NavigateTo`` option inside the multi-item task, where two things hold that a
plain ``reset()`` never produces:

* keys leave the floor as they are collected, so the option sees layouts with
  fewer keys than were placed;
* an option is launched from wherever the previous option left the agent, not
  from a reset pose.

These helpers reproduce both conditions in training and in validation, so the
policy is fitted — and the best checkpoint chosen — under the distribution the
option is actually run in.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, List, Optional

from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters for typing
    from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN


ROLLOUT_STEP_RANGE = (5, 25)


def remove_key(env: DynamicGoalEnv, color: str) -> None:
    """Take one key off the floor, exactly as collecting it does.

    ``key_positions`` and the grid are both updated, so ``get_grid_state`` and
    the DQN encoding stop seeing the key.
    """
    pos = env.key_positions.pop(color, None)
    if pos is None:
        return
    x, y = int(pos[0]), int(pos[1])
    cell = env.grid.get(x, y)
    if cell is not None and getattr(cell, "color", None) == color:
        env.grid.set(x, y, None)


def sample_present_keys(
    env: DynamicGoalEnv,
    target: str,
    present_keys_min: int,
    rng: random.Random,
) -> List[str]:
    """Delete non-target keys until a uniformly drawn number remain.

    The count on the floor is uniform over ``[present_keys_min, num_keys]``;
    the target is never removed, so ``present_keys_min`` is clamped at one.
    """
    colors = list(env.key_positions)
    if target not in colors:
        return colors
    low = max(1, int(present_keys_min))
    high = len(colors)
    if low >= high:
        return colors
    num_present = rng.randint(low, high)
    removable = [color for color in colors if color != target]
    for color in rng.sample(removable, high - num_present):
        remove_key(env, color)
    return list(env.key_positions)


def interrupted_start(
    env: DynamicGoalEnv,
    agent: "GoalConditionedDQN",
    target: str,
    rng: random.Random,
) -> Optional[int]:
    """Move the agent by greedily pursuing a different key, then hand over.

    The rollout is driven by the current policy at epsilon 0 toward a random
    present non-target colour for 5-25 steps, or until that key is picked up
    (in which case it stays off the floor). Nothing here is stored in replay
    and the environment's step counter is rewound afterwards, so the episode
    that follows has its full step budget.

    Returns the last action taken, which becomes the ``prev_action`` the
    training episode starts from, or ``None`` when no rollout was possible.
    """
    distractors = [color for color in env.key_positions if color != target]
    if not distractors:
        return None
    distractor = rng.choice(distractors)
    steps = rng.randint(*ROLLOUT_STEP_RANGE)

    # No pickup may end the episode during the rollout, whichever key the
    # greedy policy happens to walk into.
    env.true_goal = None
    prev_action: Optional[int] = None
    try:
        for _ in range(steps):
            state = env.get_grid_state()
            state["prev_action"] = prev_action
            action = agent.act(state, distractor, epsilon=0.0)
            env.step(action)
            prev_action = action
            if env.carrying is None:
                continue
            color = getattr(env.carrying, "color", None)
            if color == distractor:
                env.key_positions.pop(color, None)
                env.carrying = None
            else:
                _return_carried_key(env, color)
            break
    finally:
        env.current_goal = target
        env.mission = f"pick up the {target} key"
        env.step_count = 0
    return prev_action


def _return_carried_key(env: DynamicGoalEnv, color: Optional[str]) -> None:
    """Put an unwanted key back on the floor in front of the agent."""
    if env.carrying is None:
        return
    front_x, front_y = (int(v) for v in env.front_pos)
    if (
        0 <= front_x < env.grid.width
        and 0 <= front_y < env.grid.height
        and env.grid.get(front_x, front_y) is None
    ):
        pos = (front_x, front_y)
    else:
        pos = tuple(int(v) for v in env.agent_pos)
    env.put_obj(env.carrying, *pos)
    if color is not None:
        env.key_positions[color] = pos
    env.carrying = None
