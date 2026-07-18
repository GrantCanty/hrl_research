"""
Gymnasium wrappers for the DynamicGoalEnv.

Provides:
- FullyObservableWrapper: Converts partial observations to full grid view.
- FlatGoalObservationWrapper: Flattens the Dict observation for algorithms
  that need a flat vector.
"""

from __future__ import annotations

from typing import Tuple, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class FullyObservableWrapper(gym.ObservationWrapper):
    """
    Converts the agent's partial field-of-view observation into the full
    grid observation. Useful for algorithms that assume full observability.

    The DynamicGoalEnv already sets see_through_walls=True, so this wrapper
    is mainly for ensuring the image is the full grid rather than the
    agent-centric view.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        # Override image space to be full grid
        grid_size = env.unwrapped.width
        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(
                    low=0, high=255,
                    shape=(grid_size, grid_size, 3),
                    dtype=np.uint8,
                ),
                "direction": spaces.Discrete(4),
                "goal": env.observation_space["goal"],
                "goal_changed": env.observation_space["goal_changed"],
            }
        )

    def observation(self, obs: dict) -> dict:
        full_grid = self.env.unwrapped.grid.encode()
        # MiniGrid encodes as (width, height, 3) — object_type, color, state
        obs["image"] = full_grid
        return obs


class FlatGoalObservationWrapper(gym.ObservationWrapper):
    """
    Flattens the Dict observation space into a single 1D vector.

    Layout: [flattened_image | direction_onehot(4) | goal_onehot(K) | goal_changed(1)]

    Useful for neural-network-based agents that need a flat input.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        img_space = env.observation_space["image"]
        img_flat_size = int(np.prod(img_space.shape))
        num_goals = env.observation_space["goal"].n

        self._img_flat_size = img_flat_size
        self._num_goals = num_goals
        total_size = img_flat_size + 4 + num_goals + 1

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(total_size,), dtype=np.float32
        )

    def observation(self, obs: dict) -> np.ndarray:
        img_flat = obs["image"].flatten().astype(np.float32) / 255.0

        dir_onehot = np.zeros(4, dtype=np.float32)
        dir_onehot[obs["direction"]] = 1.0

        goal_onehot = np.zeros(self._num_goals, dtype=np.float32)
        goal_onehot[obs["goal"]] = 1.0

        goal_changed = np.array([float(obs["goal_changed"])], dtype=np.float32)

        return np.concatenate([img_flat, dir_onehot, goal_onehot, goal_changed])
