"""The doors_correct waypoint must not point at a door a key has blocked.

Keys on the floor block movement.  The reward shaping and the auxiliary loss
both come from the action-distance planner, which routes around a blocked
door, so the network's door input has to agree with them.
"""

from __future__ import annotations

import numpy as np

from hrl_termination.agents.shaping import (
    compute_navigation_features,
    get_room_door_map,
    select_correct_door,
)
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv


def _state(agent_pos, key_cells, agent_dir=0):
    env = DynamicGoalEnv(grid_size=13, layout="four_rooms", num_keys=4, key_placement="rooms", seed=0)
    env.reset(seed=0)
    state = env.get_grid_state()
    state["agent_pos"] = tuple(agent_pos)
    state["agent_dir"] = agent_dir
    state["key_positions"] = dict(key_cells)
    state["key_cells"] = dict(key_cells)
    state["carrying"] = None
    return state


# top_left room doors on 13x13: top (6, 3) and left (3, 6).  From (4, 2) the
# top door is nearer by Manhattan to a key in the bottom-right room.
AGENT = (4, 2)
TARGET = (10, 10)
TOP_DOOR, LEFT_DOOR = (6, 3), (3, 6)
TOP_APPROACH = (5, 3)
LEFT_APPROACH = (3, 5)


def test_nearer_door_wins_when_open():
    state = _state(AGENT, {"red": TARGET})
    doors = get_room_door_map(13)["top_left"]
    assert select_correct_door(state, AGENT, TARGET, doors, "red") == TOP_DOOR


def test_blocked_door_is_skipped():
    state = _state(AGENT, {"red": TARGET, "purple": TOP_APPROACH})
    doors = get_room_door_map(13)["top_left"]
    assert select_correct_door(state, AGENT, TARGET, doors, "red") == LEFT_DOOR


def test_feature_vector_flips_with_the_block():
    open_state = _state(AGENT, {"red": TARGET})
    blocked_state = _state(AGENT, {"red": TARGET, "purple": TOP_APPROACH})
    open_feat = compute_navigation_features(open_state, "red", "doors_correct", 13)
    blocked_feat = compute_navigation_features(blocked_state, "red", "doors_correct", 13)
    # Top door is to the right (+x); left door is to the left (-x).
    assert open_feat[0] > 0
    assert blocked_feat[0] < 0
    # Removing the block restores the original waypoint.
    restored = compute_navigation_features(open_state, "red", "doors_correct", 13)
    assert np.allclose(restored, open_feat)


def test_all_doors_blocked_falls_back_to_key():
    state = _state(AGENT, {"red": TARGET, "purple": TOP_APPROACH, "grey": LEFT_APPROACH})
    doors = get_room_door_map(13)["top_left"]
    assert select_correct_door(state, AGENT, TARGET, doors, "red") is None
    feat = compute_navigation_features(state, "red", "doors_correct", 13)
    expected = np.asarray([(TARGET[0] - AGENT[0]) / 12, (TARGET[1] - AGENT[1]) / 12], dtype=np.float32)
    assert np.allclose(feat, expected)


def test_distance_variant_uses_the_same_choice():
    blocked_state = _state(AGENT, {"red": TARGET, "purple": TOP_APPROACH})
    feat = compute_navigation_features(blocked_state, "red", "doors_correct_distance", 13)
    manhattan_to_left = abs(LEFT_DOOR[0] - AGENT[0]) + abs(LEFT_DOOR[1] - AGENT[1])
    assert np.isclose(feat[0], manhattan_to_left / 24)
