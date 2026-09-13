"""Regression tests for the high-severity scientific-audit fixes."""

from __future__ import annotations

import hashlib

import pytest

from hrl_termination.envs.multi_item_env import MultiItemEnv
from hrl_termination.logging.provenance import build_run_provenance
from hrl_termination.termination.learned import LearnedTermination


def _matched_env(seed: int) -> MultiItemEnv:
    env = MultiItemEnv(
        grid_size=13,
        num_keys=4,
        order_length=3,
        layout="four_rooms",
        key_placement="uniform",
        goal_change_config={
            "change_step_mode": "anchored",
            "anchor_fraction": 0.5,
            "severity": "conflicting",
        },
        seed=seed,
    )
    env.reset(seed=seed)
    return env


def test_intervention_manifest_is_deterministic_and_immutable() -> None:
    left = _matched_env(17)
    right = _matched_env(17)
    expected = left.intervention_manifest()
    assert expected == right.intervention_manifest()

    # Collection removes entries from key_positions.  Provenance must retain
    # the reset-time layout rather than leaking trajectory-dependent state.
    left.key_positions.pop(next(iter(left.key_positions)))
    assert left.intervention_manifest() == expected


def test_provenance_hashes_checkpoints_and_freezes_config(tmp_path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"scientific identity")
    record = build_run_provenance(
        repo_root=tmp_path,
        config={"seed": 7, "thresholds": [0.3, 0.5]},
        checkpoints={"primitive": checkpoint, "optional": None},
        device="cpu",
        argv=["benchmark", "--seed", "7"],
    )
    assert record["config"]["seed"] == 7
    assert record["checkpoints"]["primitive"]["sha256"] == hashlib.sha256(
        b"scientific identity"
    ).hexdigest()
    assert record["checkpoints"]["optional"] is None
    assert record["runtime"]["device"] == "cpu"


def test_learned_checkpoint_rejects_grid_and_architecture_mismatch(tmp_path) -> None:
    path = tmp_path / "termination.pt"
    LearnedTermination(grid_size=13, hidden_dim=64).save(str(path))

    with pytest.raises(ValueError, match="grid_size"):
        LearnedTermination(grid_size=9, hidden_dim=64).load(str(path))
    with pytest.raises(ValueError, match="hidden_dim"):
        LearnedTermination(grid_size=13, hidden_dim=32).load(str(path))
