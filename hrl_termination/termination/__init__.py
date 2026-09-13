"""Termination strategies β(s, o, g) — Student 2's core."""

from hrl_termination.termination.base_termination import TerminationStrategy
from hrl_termination.termination.fixed_duration import FixedDurationTermination
from hrl_termination.termination.goal_reached import GoalReachedTermination
from hrl_termination.termination.immediate import ImmediateTermination
from hrl_termination.termination.mismatch_threshold import MismatchThresholdTermination
from hrl_termination.termination.value_based import ValueBasedTermination
from hrl_termination.termination.learned import LearnedTermination
from hrl_termination.termination.deliberation_cost import DeliberationCostTermination
from hrl_termination.termination.option_critic import OptionCriticTermination
from hrl_termination.termination.trio import TRIOTermination

__all__ = [
    "TerminationStrategy",
    "FixedDurationTermination",
    "GoalReachedTermination",
    "ImmediateTermination",
    "MismatchThresholdTermination",
    "ValueBasedTermination",
    "LearnedTermination",
    "DeliberationCostTermination",
    "OptionCriticTermination",
    "TRIOTermination",
]
