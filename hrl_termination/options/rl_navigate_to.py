"""Learned version of the NavigateTo option (no online path planning)."""

from __future__ import annotations

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
from hrl_termination.options.base_option import Option


class RLNavigateToOption(Option):
    """``NavigateTo(target)`` whose intra-option policy is a trained DQN."""

    def __init__(self, target_color: str, agent: GoalConditionedDQN):
        self._target_color = target_color
        self.agent = agent

    @property
    def target_goal(self) -> str:
        return self._target_color

    @property
    def name(self) -> str:
        return f"RLNavigateTo({self._target_color})"

    def initiation_set(self, state: dict) -> bool:
        return True

    def policy(self, state: dict) -> int:
        return self.agent.act(state, self._target_color)

    def termination(self, state: dict) -> float:
        if state.get("carrying") == self._target_color:
            return 1.0
        if state["key_positions"].get(self._target_color) is None:
            return 1.0
        return 0.0
