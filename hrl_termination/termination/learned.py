"""
Strategy 5: Learned Termination Function (stub for Phase 2).

β_θ(s, o, g) — a small neural network trained end-to-end via
goal-conditioned policy gradient. This is a stub that defines the
interface and network architecture; the training loop is deferred
to Month 3 of the project.

Reference: hrl_report.tex Section 9.2 — Strategy 5.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from hrl_termination.options.base_option import Option
from hrl_termination.termination.base_termination import TerminationStrategy


class TerminationNetwork(nn.Module):
    """
    Small neural network for β_θ(s, o, g).

    Input: flattened state features + one-hot option encoding + one-hot goal.
    Output: termination probability ∈ [0, 1].

    Architecture: 2-layer MLP with ReLU activations.
    """

    def __init__(self, state_dim: int, num_options: int, num_goals: int,
                 hidden_dim: int = 64):
        super().__init__()
        input_dim = state_dim + num_options + num_goals
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class LearnedTermination(TerminationStrategy):
    """
    Learned termination function β_θ(s, o, g).

    Phase 1 (current): Uses a random or threshold-based fallback.
    Phase 2 (Month 3): Will be trained end-to-end.

    Parameters
    ----------
    num_options : int
        Number of available options.
    num_goals : int
        Number of possible goals.
    state_dim : int
        Dimensionality of the flattened state features.
    option_names : list of str
        Names of options for one-hot encoding.
    goal_names : list of str
        Names of goals for one-hot encoding.
    threshold : float
        Mismatch threshold for the fallback strategy.
    """

    def __init__(
        self,
        num_options: int = 4,
        num_goals: int = 4,
        state_dim: int = 192,  # 8*8*3 for encoded grid
        option_names: Optional[list] = None,
        goal_names: Optional[list] = None,
        threshold: float = 0.5,
    ):
        self.num_options = num_options
        self.num_goals = num_goals
        self.state_dim = state_dim
        self.option_names = option_names or [f"option_{i}" for i in range(num_options)]
        self.goal_names = goal_names or [f"goal_{i}" for i in range(num_goals)]
        self.threshold = threshold
        self._trained = False

        # Initialise network if PyTorch is available
        if TORCH_AVAILABLE:
            self.network = TerminationNetwork(state_dim, num_options, num_goals)
        else:
            self.network = None

    @property
    def name(self) -> str:
        status = "trained" if self._trained else "untrained"
        return f"learned({status})"

    def should_terminate(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
        mismatch_signal: float,
        step_count: int,
        goal_changed: bool = False,
        **kwargs: Any,
    ) -> bool:
        """
        Decide termination using the neural network (if trained)
        or a mismatch-threshold fallback (if untrained).
        """
        # Check natural termination
        if active_option.termination(state) >= 1.0:
            return True

        if not self._trained or self.network is None:
            # Fallback: mismatch-threshold termination
            return mismatch_signal > self.threshold

        # Neural network inference
        x = self._encode_input(state, active_option, current_goal)
        with torch.no_grad():
            prob = self.network(x).item()
        return prob > 0.5

    def _encode_input(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
    ) -> torch.Tensor:
        """Encode (state, option, goal) into a flat tensor for the network."""
        # Flatten grid encoding
        walkable = state["walkable"].flatten().astype(np.float32)
        # Pad or truncate to state_dim
        if len(walkable) < self.state_dim:
            state_vec = np.zeros(self.state_dim, dtype=np.float32)
            state_vec[:len(walkable)] = walkable
        else:
            state_vec = walkable[:self.state_dim]

        # One-hot option
        option_vec = np.zeros(self.num_options, dtype=np.float32)
        if active_option.target_goal in self.goal_names:
            idx = self.goal_names.index(active_option.target_goal)
            if idx < self.num_options:
                option_vec[idx] = 1.0

        # One-hot goal
        goal_vec = np.zeros(self.num_goals, dtype=np.float32)
        if current_goal in self.goal_names:
            goal_vec[self.goal_names.index(current_goal)] = 1.0

        combined = np.concatenate([state_vec, option_vec, goal_vec])
        return torch.from_numpy(combined).unsqueeze(0)

    def reset(self) -> None:
        """Reset episode state."""
        pass

    # ------------------------------------------------------------------
    # Training interface (Phase 2 — to be implemented in Month 3)
    # ------------------------------------------------------------------

    def train_step(self, batch: dict) -> dict:
        """
        Perform one training step on a batch of transitions.

        TODO: Implement goal-conditioned policy gradient update
        analogous to Option-Critic's termination gradient.

        Parameters
        ----------
        batch : dict
            Training batch with keys: states, options, goals,
            mismatch_signals, rewards, dones.

        Returns
        -------
        dict
            Training metrics (loss, etc.).
        """
        raise NotImplementedError(
            "Training loop not yet implemented. "
            "This is planned for Month 3 of the project."
        )
