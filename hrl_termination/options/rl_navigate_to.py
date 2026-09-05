"""Learned version of the NavigateTo option (no online path planning)."""

from __future__ import annotations

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
from hrl_termination.options.base_option import Option


class RLNavigateToOption(Option):
    """``NavigateTo(target)`` whose intra-option policy is a trained DQN."""

    def __init__(self, target_color: str, agent: GoalConditionedDQN, anti_oscillation: bool = True):
        self._target_color = target_color
        self.agent = agent
        self._steps_executed: int = 0
        self._anti_oscillation: bool = anti_oscillation
        self._recent_positions: list[tuple[int, int]] = []
        self._prev_action: int | None = None

    @property
    def target_goal(self) -> str:
        return self._target_color

    @property
    def name(self) -> str:
        return f"RLNavigateTo({self._target_color})"

    @property
    def steps_executed(self) -> int:
        return self._steps_executed

    def reset(self) -> None:
        self._steps_executed = 0
        self._recent_positions.clear()
        self._prev_action: int | None = None

    def initiation_set(self, state: dict) -> bool:
        return True

    def policy(self, state: dict) -> int:
        self._steps_executed += 1
        if "prev_action" not in state:
            state["prev_action"] = self._prev_action
        pos = state.get("agent_pos")
        action = self.agent.act(state, self._target_color)

        '''if self._anti_oscillation and pos is not None:
            self._recent_positions.append((int(pos[0]), int(pos[1])))
            if len(self._recent_positions) >= 4 and len(set(self._recent_positions[-4:])) == 1:
                from hrl_termination.agents.goal_conditioned_dqn import valid_action_mask
                mask = valid_action_mask(state)
                if mask[2]:  # action 2 is forward
                    action = 2
                    self._recent_positions.clear()'''

        self._prev_action = action
        return action

    def termination(self, state: dict) -> float:
        if state.get("carrying") == self._target_color:
            return 1.0
        # The option reached its key and grabbed it, but the environment refused
        # the pickup and put the key back: that the order no longer wants this
        # colour is the meta-policy's problem, not the option's.  Without
        # terminating here the option would grab the key again on the very next
        # step, for ever.
        if state.get("wrong_pickup") == self._target_color:
            return 1.0
        if state.get("key_positions", {}).get(self._target_color) is None:
            return 1.0
        return 0.0
