"""
Strategy 5: Learned Termination Function β_θ(s, o, g).

A neural network trained end-to-end to output option termination probability P(terminate | s, o, g)
balancing task performance against explicit deliberation costs.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from hrl_termination.options.base_option import Option
from hrl_termination.options.meta_policy import extract_smdp_features
from hrl_termination.termination.base_termination import TerminationStrategy


class TerminationNetwork(nn.Module):
    """
    Neural network for β_θ(s, o, g).
    
    Outputs termination logit and probability ∈ [0, 1].
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logit."""
        return self.net(x).squeeze(-1)

    def probability(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid probability."""
        return torch.sigmoid(self.forward(x))


class LearnedTermination(TerminationStrategy):
    """
    Learned termination function β_θ(s, o, g).

    Parameters
    ----------
    goal_colors : list of str
        Color names of possible goals.
    grid_size : int
        Grid size for feature normalization.
    hidden_dim : int
        Hidden dimension of MLP.
    deliberation_cost : float
        Switching penalty ζ, in primitive actions: how many actions switching
        must save before it is worth doing.
    lr : float
        Learning rate.
    device : str
        Torch device.
    advantage_type : str, optional
        Which switching advantage the training run used ("distance" or "q").
        Recorded in the checkpoint and surfaced in :attr:`name` so runs trained
        under different advantage definitions cannot be confused. ``None`` for
        checkpoints saved before the field existed.
    """

    def __init__(
        self,
        goal_colors: List[str] = ("red", "blue", "green", "yellow"),
        grid_size: int = 13,
        hidden_dim: int = 64,
        deliberation_cost: float = 2.0,
        lr: float = 1e-3,
        device: str = "cpu",
        checkpoint_path: Optional[str] = None,
        advantage_type: Optional[str] = None,
    ):
        self.goal_colors = list(goal_colors)
        self.grid_size = grid_size
        self.deliberation_cost = deliberation_cost
        self.advantage_type = advantage_type
        self.device = torch.device(device)

        dummy_s = extract_smdp_features({"agent_pos": (1, 1)}, self.goal_colors, self.grid_size)
        # s_feat (len) + option_onehot (4) + in_order (1) + option_age (1) + mismatch (1)
        self.input_dim = len(dummy_s) + len(self.goal_colors) + 3

        self.network = TerminationNetwork(self.input_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self._trained = False

        if checkpoint_path is not None:
            self.load(checkpoint_path)

    @property
    def name(self) -> str:
        status = f"cost={self.deliberation_cost:g}"
        if self.advantage_type:
            status += f",adv={self.advantage_type}"
        return f"learned({status})"

    def extract_features(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
        mismatch_signal: float,
    ) -> np.ndarray:
        """Construct full state-option feature vector for the termination network."""
        s_feat = extract_smdp_features(state, self.goal_colors, self.grid_size)
        
        # Option one-hot
        opt_onehot = [0.0] * len(self.goal_colors)
        target_color = getattr(active_option, "target_goal", current_goal)
        if target_color in self.goal_colors:
            opt_onehot[self.goal_colors.index(target_color)] = 1.0
            
        unfulfilled = state.get("unfulfilled_order", [current_goal])
        is_in_order = 1.0 if target_color in unfulfilled else 0.0
        option_age = min(1.0, float(getattr(active_option, "steps_executed", 0)) / 50.0)
        
        all_feats = np.concatenate([
            s_feat,
            np.array(opt_onehot, dtype=np.float32),
            np.array([is_in_order, option_age, float(mismatch_signal)], dtype=np.float32),
        ])
        return all_feats

    def termination_probability(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
        mismatch_signal: float,
    ) -> float:
        """Compute β_θ(s, o, g) probability."""
        if active_option.termination(state) >= 1.0:
            return 1.0

        feat = self.extract_features(state, active_option, current_goal, mismatch_signal)
        feat_t = torch.tensor(feat, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            prob = self.network.probability(feat_t).item()
        return float(prob)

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
        """Decide whether to terminate the active option."""
        # Natural termination always triggers
        if active_option.termination(state) >= 1.0:
            return True

        # Anti-chattering: do not interrupt a valid goal on its very first steps
        if mismatch_signal == 0.0 and step_count < 5:
            return False

        prob = self.termination_probability(state, active_option, current_goal, mismatch_signal)
        return prob > 0.5

    def train_step(self, features_list: List[np.ndarray], actions_list: List[int], advantages_list: List[float]) -> float:
        """Perform policy-gradient update on collected termination trajectory."""
        if not features_list:
            return 0.0

        x_t = torch.tensor(np.array(features_list), dtype=torch.float32, device=self.device)
        a_t = torch.tensor(np.array(actions_list), dtype=torch.float32, device=self.device)
        adv_t = torch.tensor(np.array(advantages_list), dtype=torch.float32, device=self.device)

        logits = self.network(x_t)
        # Binary cross entropy with logits against taken action weighted by advantage
        bce_loss = F.binary_cross_entropy_with_logits(logits, a_t, reduction="none")
        weighted_loss = bce_loss * adv_t

        pos_mask = (a_t == 1)
        neg_mask = (a_t == 0)
        if pos_mask.any() and neg_mask.any():
            policy_loss = 0.5 * weighted_loss[pos_mask].mean() + 0.5 * weighted_loss[neg_mask].mean()
        else:
            policy_loss = weighted_loss.mean()

        self.optimizer.zero_grad()
        policy_loss.backward()
        self.optimizer.step()
        self._trained = True

        return float(policy_loss.item())

    def save(self, path: str) -> None:
        """Save model weights and the metadata needed to interpret ζ."""
        torch.save({
            "network": self.network.state_dict(),
            "input_dim": self.input_dim,
            "goal_colors": self.goal_colors,
            "grid_size": self.grid_size,
            "deliberation_cost": self.deliberation_cost,
            "advantage_type": self.advantage_type,
        }, path)

    def load(self, path: str) -> None:
        """Load model weights.

        ``advantage_type`` is absent from checkpoints saved before it was
        recorded; those load unchanged and keep whatever value the instance was
        constructed with.
        """
        data = torch.load(path, map_location=self.device)
        self.network.load_state_dict(data["network"])
        if data.get("advantage_type") is not None:
            self.advantage_type = data["advantage_type"]
        self._trained = True
