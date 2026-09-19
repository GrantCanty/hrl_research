"""Unit tests for the multi-candidate concurrent sweep script."""

from __future__ import annotations

import tempfile
from pathlib import Path
import pytest

from scripts.sweep_primitive_dqn import (
    CandidateConfig,
    CandidateSlot,
    build_sweep_candidates,
    render_leaderboard_table,
    train_concurrent_candidates,
)
from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN


def test_build_sweep_candidates():
    class DummyArgs:
        sweep_config = None
        sweep_preset = "stability"
        sweep_gammas = [0.90, 0.95]
        sweep_lrs = [1e-4, 3e-4]
        sweep_min_epsilons = None
        sweep_replay_capacities = None
        sweep_taus = None
        sweep_dueling = None

    base_cfg = CandidateConfig(experiment_name="base")
    candidates = build_sweep_candidates(DummyArgs(), base_cfg, Path("/tmp"))
    # 2 gammas x 2 lrs = 4 candidates
    assert len(candidates) == 4
    gammas = {c.gamma for c in candidates}
    lrs = {c.learning_rate for c in candidates}
    assert gammas == {0.90, 0.95}
    assert lrs == {1e-4, 3e-4}


def test_build_sweep_candidates_with_indices_and_grid():
    class DummyArgs:
        indices = "5,6"
        sweep_config = None
        sweep_preset = "stability"
        sweep_gammas = [0.95, 0.98]
        sweep_lrs = [9e-6, 1e-5]
        sweep_min_epsilons = None
        sweep_replay_capacities = None
        sweep_taus = None
        sweep_dueling = None

    base_cfg = CandidateConfig(experiment_name="base", decay_fraction=0.109375)
    candidates = build_sweep_candidates(DummyArgs(), base_cfg, Path("/tmp"))
    # 2 indices x 2 gammas x 2 lrs = 8 candidates
    assert len(candidates) == 8
    assert all(c.decay_fraction == 0.109375 for c in candidates)
    aux_weights = {c.auxiliary_oracle_loss_weight for c in candidates}
    assert aux_weights == {0.0, 0.01}
    assert {c.gamma for c in candidates} == {0.95, 0.98}
    assert {c.learning_rate for c in candidates} == {9e-6, 1e-5}


def test_user_flags_in_build_candidates():
    class DummyArgs:
        indices = "5,6"
        sweep_config = None
        sweep_preset = "stability"
        sweep_gammas = [0.95]
        sweep_lrs = [1e-5]
        sweep_min_epsilons = None
        sweep_replay_capacities = None
        sweep_taus = None
        sweep_dueling = None
        auxiliary_margin = 0.3
        auxiliary_oracle_loss_weight = 0.075

    base_cfg = CandidateConfig(
        experiment_name="base",
        successful_replay_fraction=0.2,
        evaluation_interval=500,
        evaluation_episodes=500,
        auxiliary_margin=0.3,
        min_epsilon=0.02,
    )
    candidates = build_sweep_candidates(DummyArgs(), base_cfg, Path("/tmp"))
    assert len(candidates) == 2
    # Cond 5 keeps aux weight 0.0
    c5 = [c for c in candidates if "cond5" in c.experiment_name][0]
    # Cond 6 gets overridden to 0.075
    c6 = [c for c in candidates if "cond6" in c.experiment_name][0]
    assert c5.auxiliary_oracle_loss_weight == 0.0
    assert c6.auxiliary_oracle_loss_weight == 0.075
    assert c5.auxiliary_margin == 0.3
    assert c6.auxiliary_margin == 0.3
    assert c5.min_epsilon == 0.02
    assert c6.min_epsilon == 0.02
    assert c5.successful_replay_fraction == 0.2
    assert c5.evaluation_interval == 500
    assert c5.evaluation_episodes == 500




def test_concurrent_candidates_dry_run():
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)
        c1 = CandidateConfig(
            experiment_name="agent_g90",
            gamma=0.90,
            episodes=6,
            evaluation_interval=3,
            evaluation_episodes=2,
            checkpoint_path=str(out_dir / "agent_g90.pt"),
        )
        c2 = CandidateConfig(
            experiment_name="agent_g95",
            gamma=0.95,
            episodes=6,
            evaluation_interval=3,
            evaluation_episodes=2,
            checkpoint_path=str(out_dir / "agent_g95.pt"),
        )

        results = train_concurrent_candidates([c1, c2], device="cpu", output_dir=out_dir)
        assert len(results) == 2
        for r in results:
            assert r["episodes"] == 6
            assert Path(r["checkpoint_path"]).exists()
            # Verify checkpoint is loadable by standard GoalConditionedDQN
            loaded = GoalConditionedDQN.load(r["checkpoint_path"], device="cpu")
            assert len(loaded.goal_names) == 6

        table = render_leaderboard_table(results)
        assert "agent_g90" in table
        assert "agent_g95" in table


def test_candidate_gpu_partitioning_by_index():
    class DummyArgs:
        indices = "5,6"
        sweep_config = None
        sweep_preset = "stability"
        sweep_gammas = [0.95, 0.97, 0.98]
        sweep_lrs = [9e-6, 1e-5]
        sweep_min_epsilons = None
        sweep_replay_capacities = None
        sweep_taus = None
        sweep_dueling = None

    base_cfg = CandidateConfig(experiment_name="base")
    candidates = build_sweep_candidates(DummyArgs(), base_cfg, Path("/tmp"))
    assert len(candidates) == 12

    devices = ["cuda:0", "cuda:1"]
    chunks_per_device = [[] for _ in range(len(devices))]
    idx_list = [5, 6]
    idx_to_slot = {idx: d_idx % len(devices) for d_idx, idx in enumerate(idx_list)}
    for cand in candidates:
        for idx in idx_list:
            if cand.experiment_name.startswith(f"cond{idx}_"):
                chunks_per_device[idx_to_slot[idx]].append(cand)
                break

    # cuda:0 should get all index 5 candidates (6 total: 3 gammas x 2 lrs)
    assert len(chunks_per_device[0]) == 6
    assert all("cond5" in c.experiment_name for c in chunks_per_device[0])
    lrs_gpu0 = [c.learning_rate for c in chunks_per_device[0]]
    assert lrs_gpu0.count(9e-6) == 3
    assert lrs_gpu0.count(1e-5) == 3

    # cuda:1 should get all index 6 candidates (6 total: 3 gammas x 2 lrs)
    assert len(chunks_per_device[1]) == 6
    assert all("cond6" in c.experiment_name for c in chunks_per_device[1])
    lrs_gpu1 = [c.learning_rate for c in chunks_per_device[1]]
    assert lrs_gpu1.count(9e-6) == 3
    assert lrs_gpu1.count(1e-5) == 3

