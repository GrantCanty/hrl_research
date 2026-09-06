"""Six-colour palette, uniform key placement and the training distribution.

With four colours and three-item orders exactly one colour is unused, so a
"compatible" replacement — an unused key already within a short detour of the
running path — almost never exists and most interventions are skipped. Six
colours leave three unused, and scattering the keys instead of pinning one per
room puts them on shared routes; the exposure test below is what that buys.

The training-distribution tests cover the two ways the deployed option differs
from a reset episode: keys already collected, and a start reached partway
through someone else's trajectory.
"""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import pytest

from hrl_termination.agents.episode_sampling import (
    interrupted_start,
    sample_present_keys,
)
from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
from hrl_termination.agents.shaping import ActionDistanceOracle
from hrl_termination.envs.dynamic_goal_env import GOAL_COLORS, DynamicGoalEnv
from hrl_termination.envs.multi_item_env import MultiItemEnv


ROOT = Path(__file__).parent.parent
WAIT = 6
SEEDS = range(100)

# Key placements produced by the one-key-per-room code path before uniform
# placement existed. ``key_placement="rooms"`` must still reproduce them.
ROOMS_LAYOUT_BASELINE = {
    0: {"red": (2, 2), "blue": (8, 3), "green": (1, 8), "yellow": (7, 8)},
    1: {"red": (3, 1), "blue": (8, 2), "green": (5, 7), "yellow": (8, 8)},
    7: {"red": (4, 5), "blue": (11, 1), "green": (2, 7), "yellow": (7, 8)},
    42: {"red": (3, 1), "blue": (9, 1), "green": (5, 8), "yellow": (7, 9)},
    123: {"red": (1, 5), "blue": (8, 4), "green": (1, 11), "yellow": (8, 10)},
}


def _uniform_env(seed: int, num_keys: int = 6) -> DynamicGoalEnv:
    return DynamicGoalEnv(
        grid_size=13,
        num_keys=num_keys,
        layout="four_rooms",
        key_placement="uniform",
        max_steps=150,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Palette and placement
# ---------------------------------------------------------------------------


def test_palette_has_six_distinct_minigrid_colours() -> None:
    from minigrid.core.constants import COLOR_NAMES

    assert len(GOAL_COLORS) == 6
    assert len(set(GOAL_COLORS)) == 6
    assert set(GOAL_COLORS) <= set(COLOR_NAMES)


def test_uniform_placement_is_legal_and_shares_rooms() -> None:
    rooms_with_two_or_more = 0
    for seed in SEEDS:
        env = _uniform_env(seed)
        try:
            env.reset(seed=seed)
            positions = env.key_positions
            assert sorted(positions) == sorted(GOAL_COLORS), seed
            assert len(set(positions.values())) == len(positions), seed
            assert not set(positions.values()) & env.doorway_cells, seed
            assert tuple(env.agent_pos) not in set(positions.values()), seed

            rooms = [env.room_for_position(pos) for pos in positions.values()]
            assert all(room is not None for room in rooms), seed
            counts: dict[str, int] = {}
            for room in rooms:
                counts[room] = counts.get(room, 0) + 1
            if max(counts.values()) >= 2:
                rooms_with_two_or_more += 1
        finally:
            env.close()
    # Six keys in four rooms: some room always holds at least two.
    assert rooms_with_two_or_more == len(SEEDS)


def test_uniform_placement_leaves_every_key_reachable() -> None:
    for seed in list(SEEDS)[:25]:
        env = _uniform_env(seed)
        try:
            env.reset(seed=seed)
            for color in GOAL_COLORS:
                assert (
                    ActionDistanceOracle(color).distance(env.get_grid_state())
                    is not None
                ), (seed, color)
        finally:
            env.close()


@pytest.mark.parametrize("seed", sorted(ROOMS_LAYOUT_BASELINE))
def test_rooms_placement_reproduces_the_previous_layout(seed: int) -> None:
    env = DynamicGoalEnv(
        grid_size=13,
        num_keys=4,
        layout="four_rooms",
        key_placement="rooms",
        max_steps=150,
        seed=seed,
    )
    try:
        env.reset(seed=seed)
        assert env.key_positions == ROOMS_LAYOUT_BASELINE[seed]
        assert env.goal_rooms == {
            "red": "top_left",
            "blue": "top_right",
            "green": "bottom_left",
            "yellow": "bottom_right",
        }
    finally:
        env.close()


def test_rooms_placement_rejects_more_keys_than_rooms() -> None:
    with pytest.raises(ValueError, match="one key per room"):
        DynamicGoalEnv(
            grid_size=13, num_keys=6, layout="four_rooms",
            key_placement="rooms", max_steps=150, seed=0,
        ).reset(seed=0)


# ---------------------------------------------------------------------------
# Intervention exposure
# ---------------------------------------------------------------------------


def _exposure_rate(severity: str, num_keys: int, key_placement: str) -> float:
    """Fraction of seeds on which the planned order change actually fires."""
    fired = 0
    for seed in SEEDS:
        env = MultiItemEnv(
            grid_size=13,
            num_keys=num_keys,
            order_length=3,
            layout="four_rooms",
            key_placement=key_placement,
            max_steps=250,
            goal_change_config=dict(
                change_step_mode="anchored",
                anchor_fraction=0.5,
                severity=severity,
                compatible_max_detour=2,
                conflicting_min_detour=4,
                decoy_duration=10,
                selection_reference="initial_agent",
            ),
            seed=seed,
        )
        try:
            env.reset(seed=seed)
            for _ in range(250):
                _, _, terminated, truncated, info = env.step(WAIT)
                if info["order_change_event"] is not None:
                    fired += 1
                    break
                if terminated or truncated:
                    break
        finally:
            env.close()
    return fired / len(SEEDS)


def test_six_keys_expose_compatible_and_conflicting_changes(capsys) -> None:
    compatible = _exposure_rate("compatible", 6, "uniform")
    conflicting = _exposure_rate("conflicting", 6, "uniform")
    old_compatible = _exposure_rate("compatible", 4, "rooms")
    with capsys.disabled():
        print(
            f"\nanchored exposure over {len(SEEDS)} seeds — "
            f"6 keys uniform: compatible {compatible:.0%}, "
            f"conflicting {conflicting:.0%}; "
            f"4 keys per-room (old): compatible {old_compatible:.0%}"
        )
    assert compatible >= 0.60, compatible
    assert conflicting >= 0.90, conflicting


# ---------------------------------------------------------------------------
# Training distribution
# ---------------------------------------------------------------------------


def _agent(env: DynamicGoalEnv) -> GoalConditionedDQN:
    return GoalConditionedDQN(
        env.goal_colors, env.grid.width, hidden_dim=32, seed=0,
        feature_strategy="doors_correct",
    )


def test_sample_present_keys_removes_keys_everywhere_they_are_seen() -> None:
    env = _uniform_env(0)
    try:
        env.reset(seed=0)
        target = "red"
        agent = _agent(env)
        rng = random.Random(0)
        present = sample_present_keys(env, target, present_keys_min=1, rng=rng)
        removed = [c for c in GOAL_COLORS if c not in present]

        assert target in present
        assert 1 <= len(present) <= len(GOAL_COLORS)
        state = env.get_grid_state()
        encoded = agent.encode(state, target)
        offset = 2 + 4 + env.grid.width ** 2 + 2
        for color in removed:
            assert color not in env.key_positions
            assert color not in state["key_cells"]
            index = offset + 3 * agent.goal_names.index(color)
            assert list(encoded[index:index + 3]) == [0.0, 0.0, 0.0]
        for color in present:
            index = offset + 3 * agent.goal_names.index(color)
            assert encoded[index + 2] == 1.0
    finally:
        env.close()


def test_sample_present_keys_covers_the_whole_range() -> None:
    counts = set()
    rng = random.Random(7)
    for seed in range(60):
        env = _uniform_env(seed)
        try:
            env.reset(seed=seed)
            counts.add(len(sample_present_keys(env, "red", 1, rng)))
        finally:
            env.close()
    assert counts == set(range(1, len(GOAL_COLORS) + 1))


class _Walker:
    """Stand-in policy that advances and picks a key up when it faces one.

    An untrained network is a fixed argmax and frequently just spins on the
    spot, which says nothing about whether the helper works.
    """

    def __init__(self) -> None:
        self.poses: list[tuple] = []

    def act(self, state, target_goal, epsilon=0.0):
        from hrl_termination.agents.goal_conditioned_dqn import valid_action_mask

        self.poses.append((tuple(state["agent_pos"]), int(state["agent_dir"])))
        mask = valid_action_mask(state)
        for action in (3, 2, 1):
            if mask[action]:
                return action
        return 0


def test_interrupted_start_moves_the_agent_and_sets_prev_action(capsys) -> None:
    moved = 0
    seeds = range(40)
    for seed in seeds:
        env = _uniform_env(seed)
        try:
            env.reset(seed=seed)
            env.current_goal = "red"
            reset_pose = (tuple(env.agent_pos), int(env.agent_dir))
            keys_before = set(env.key_positions)
            walker = _Walker()
            prev_action = interrupted_start(env, walker, "red", random.Random(seed))

            assert prev_action in range(5)
            # The rollout really ran: it consulted the policy at least the
            # minimum number of times, starting from the reset pose.
            assert len(walker.poses) >= 1
            assert walker.poses[0] == reset_pose
            if (tuple(env.agent_pos), int(env.agent_dir)) != reset_pose:
                moved += 1
            # It must not eat into the training episode's budget, nor leave the
            # environment retargeted or the agent encumbered.
            assert env.step_count == 0
            assert env.carrying is None
            assert env.current_goal == "red"
            assert env.true_goal == "red"
            assert "red" in env.key_positions
            collected = keys_before - set(env.key_positions)
            assert "red" not in collected
            for color in collected:
                assert color not in env.get_grid_state()["key_cells"]
        finally:
            env.close()
    with capsys.disabled():
        print(
            f"\ninterrupted starts that left the reset pose: "
            f"{moved}/{len(seeds)}"
        )
    assert moved >= 0.8 * len(seeds), moved


def test_interrupted_start_runs_with_the_real_network() -> None:
    for seed in range(10):
        env = _uniform_env(seed)
        try:
            env.reset(seed=seed)
            env.current_goal = "red"
            prev_action = interrupted_start(
                env, _agent(env), "red", random.Random(seed)
            )
            assert prev_action in range(5)
            assert env.step_count == 0
            assert env.true_goal == "red"
        finally:
            env.close()


# ---------------------------------------------------------------------------
# Backwards compatibility with the four-colour checkpoints
# ---------------------------------------------------------------------------


PRIMITIVE_CHECKPOINT = ROOT / (
    "checkpoints/primitive_dqns/primitive_doors_correct_reward_bfs_action_oracle"
    "_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt"
)
META_CHECKPOINT = ROOT / "checkpoints/meta_policy/meta_policy_dqn.best.pt"


@pytest.mark.skipif(
    not PRIMITIVE_CHECKPOINT.is_file(), reason="four-colour checkpoint not present"
)
def test_four_colour_checkpoint_still_loads() -> None:
    agent = GoalConditionedDQN.load(str(PRIMITIVE_CHECKPOINT))
    assert agent.goal_names == ["red", "blue", "green", "yellow"]
    assert len(agent.goal_names) == 4
    assert agent.auxiliary_margin == 0.1


@pytest.mark.skipif(
    not (PRIMITIVE_CHECKPOINT.is_file() and META_CHECKPOINT.is_file()),
    reason="four-colour checkpoints not present",
)
def test_four_colour_benchmark_runs_end_to_end(tmp_path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/compare_multi_item_agents.py"),
            "--dqn_checkpoint", str(PRIMITIVE_CHECKPOINT),
            "--meta_checkpoint", str(META_CHECKPOINT),
            "--num_keys", "4",
            "--key_placement", "rooms",
            "--num_episodes", "3",
            "--no_detector_diagnostics",
            "--single_thread",
            "--output_dir", str(tmp_path),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert (tmp_path / "summary.json").is_file() or any(tmp_path.glob("*.json"))


@pytest.mark.skipif(
    not PRIMITIVE_CHECKPOINT.is_file(), reason="four-colour checkpoint not present"
)
def test_num_keys_disagreeing_with_the_checkpoint_is_rejected() -> None:
    from hrl_termination.agents.goal_conditioned_dqn import checkpoint_goal_colors

    agent = GoalConditionedDQN.load(str(PRIMITIVE_CHECKPOINT))
    assert checkpoint_goal_colors(agent, None) == agent.goal_names
    assert checkpoint_goal_colors(agent, 4) == agent.goal_names
    with pytest.raises(ValueError, match="disagrees with the DQN checkpoint"):
        checkpoint_goal_colors(agent, 6)
