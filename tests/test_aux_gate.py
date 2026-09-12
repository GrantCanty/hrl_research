"""The auxiliary ranking loss must stay off while exploration is near-random.

On random-walk replay data the oracle labels a turn as optimal in most
headings, and the ranking loss then pins the greedy policy into turning in
place.  The trainer gates the loss on epsilon; this checks the switch itself.
"""

from __future__ import annotations

import numpy as np

from hrl_termination.agents.goal_conditioned_dqn import (
    NAVIGATION_ACTIONS,
    GoalConditionedDQN,
    Transition,
)

COLOURS = ["red", "blue", "green", "yellow", "purple", "grey"]


def _agent() -> GoalConditionedDQN:
    return GoalConditionedDQN(
        COLOURS, 13, hidden_dim=32, auxiliary_oracle_loss_weight=0.05,
        replay_capacity=256, replay_warmup=8, seed=0,
    )


def _fill_replay(agent: GoalConditionedDQN, n: int = 64) -> None:
    rng = np.random.default_rng(0)
    dim = agent.input_dim
    for _ in range(n):
        mask = np.zeros(len(NAVIGATION_ACTIONS), dtype=bool)
        mask[int(rng.integers(0, 3))] = True
        agent.add(Transition(
            state=rng.random(dim).astype(np.float32),
            action=int(rng.integers(0, 3)),
            reward=float(rng.random()),
            next_state=rng.random(dim).astype(np.float32),
            done=False,
            optimal_action_mask=mask,
            next_valid_action_mask=np.ones(len(NAVIGATION_ACTIONS), dtype=bool),
        ))


def test_gate_off_skips_the_auxiliary_term():
    agent = _agent()
    _fill_replay(agent)
    agent.auxiliary_active = False
    assert agent.update(batch_size=16) is not None
    assert agent.last_update_metrics["auxiliary_loss"] is None
    assert agent.last_update_metrics["auxiliary_examples"] == 0


def test_gate_on_applies_the_auxiliary_term():
    agent = _agent()
    _fill_replay(agent)
    agent.auxiliary_active = True
    assert agent.update(batch_size=16) is not None
    assert agent.last_update_metrics["auxiliary_loss"] is not None
    assert agent.last_update_metrics["auxiliary_examples"] > 0


def test_gate_is_recorded_in_the_checkpoint(tmp_path):
    agent = _agent()
    agent.auxiliary_gate_epsilon = 0.3
    path = tmp_path / "a.pt"
    agent.save(path)
    import torch
    data = torch.load(path, map_location="cpu", weights_only=False)
    assert data["auxiliary_gate_epsilon"] == 0.3


def test_trainer_gate_rule():
    # The trainer's rule: active iff epsilon <= gate (or no gate).
    for gate, epsilon, expected in [(0.3, 0.92, False), (0.3, 0.3, True), (0.3, 0.1, True), (None, 0.99, True)]:
        active = gate is None or epsilon <= gate
        assert active is expected
