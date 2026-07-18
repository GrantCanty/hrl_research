"""Custom MiniGrid environments with dynamic goal changes."""

from hrl_termination.envs.goal_change_generator import GoalChangeGenerator
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv

__all__ = ["GoalChangeGenerator", "DynamicGoalEnv"]
