"""Reproducibility of learned-termination training and checkpoint metadata.

Two runs of ``scripts/train_learned_termination.py`` with identical arguments
must produce identical network weights; a different ``--seed`` must not.  The
checkpoint must carry the deliberation cost, advantage type, seed and tie
margin it was trained with, and ``LearnedTermination.load`` must restore the
deliberation cost rather than displaying the checkpoint under the caller's.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "train_learned_termination.py"
DQN = (
    REPO / "checkpoints" / "primitive_dqns"
    / "primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt"
)
META = REPO / "checkpoints" / "meta_policy" / "meta_policy_dqn.best.pt"

pytestmark = pytest.mark.skipif(
    not (DQN.exists() and META.exists()),
    reason="trained primitive/meta checkpoints not present",
)


def _train(out: Path, seed: int, episodes: int = 4) -> dict:
    cmd = [
        sys.executable, str(SCRIPT),
        "--dqn_checkpoint", str(DQN),
        "--meta_checkpoint", str(META),
        "--episodes", str(episodes),
        "--eval_interval", str(episodes),
        "--seed", str(seed),
        "--checkpoint_out", str(out),
    ]
    subprocess.run(cmd, check=True, cwd=REPO, capture_output=True, text=True)
    last = out.with_name(f"{out.stem}.last{out.suffix}")
    return torch.load(last, map_location="cpu")


def _same_weights(a: dict, b: dict) -> bool:
    return all(torch.equal(a["network"][k], b["network"][k]) for k in a["network"])


def test_same_seed_gives_identical_checkpoint(tmp_path):
    a = _train(tmp_path / "a.pt", seed=7)
    b = _train(tmp_path / "b.pt", seed=7)
    assert _same_weights(a, b)


def test_different_seed_gives_different_checkpoint(tmp_path):
    a = _train(tmp_path / "a.pt", seed=7)
    c = _train(tmp_path / "c.pt", seed=8)
    assert not _same_weights(a, c)


def test_checkpoint_records_provenance(tmp_path):
    data = _train(tmp_path / "p.pt", seed=11)
    assert data["seed"] == 11
    assert data["advantage_type"] == "distance"
    assert data["deliberation_cost"] == pytest.approx(2.0)
    assert data["tie_margin"] == pytest.approx(0.05)
    assert data["training_estimator"] == "on_policy_bernoulli_advantage_pg_v1"


def test_load_restores_deliberation_cost(tmp_path):
    from hrl_termination.termination.learned import LearnedTermination

    model = LearnedTermination(deliberation_cost=3.5, seed=1, tie_margin=0.0)
    path = tmp_path / "z.pt"
    model.save(str(path))

    other = LearnedTermination(deliberation_cost=2.0)
    other.load(str(path))
    assert other.deliberation_cost == pytest.approx(3.5)
    assert other.train_seed == 1
    assert other.train_tie_margin == pytest.approx(0.0)


def test_legacy_checkpoint_without_metadata_loads(tmp_path):
    from hrl_termination.termination.learned import LearnedTermination

    model = LearnedTermination(deliberation_cost=2.0)
    path = tmp_path / "legacy.pt"
    torch.save({"network": model.network.state_dict()}, path)

    other = LearnedTermination(deliberation_cost=2.0)
    other.load(str(path))
    assert other.deliberation_cost == pytest.approx(2.0)
    assert other.train_seed is None
    assert other.training_estimator == "legacy_unknown"
