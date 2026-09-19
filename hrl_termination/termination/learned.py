"""
Strategy 5: Learned Termination Function β_θ(s, o, g).

A neural network trained end-to-end to output option termination probability P(terminate | s, o, g)
balancing task performance against explicit deliberation costs.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from hrl_termination.envs.dynamic_goal_env import GOAL_COLORS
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


def _safe_device(device: str | torch.device | None) -> torch.device:
    """Return device, falling back to 'cpu' if CUDA/MPS is unavailable."""
    if device is None:
        return torch.device("cpu")
    try:
        d = torch.device(device)
        if d.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        if d.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return torch.device("cpu")
        return d
    except Exception:
        return torch.device("cpu")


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

    SCIENTIFIC_TRAINING_ESTIMATOR = "on_policy_bernoulli_advantage_pg_v1"

    def __init__(
        self,
        goal_colors: Sequence[str] = GOAL_COLORS,
        grid_size: int = 13,
        hidden_dim: int = 64,
        deliberation_cost: float = 2.0,
        lr: float = 1e-3,
        device: str = "cpu",
        checkpoint_path: Optional[str] = None,
        seed: Optional[int] = None,
        tie_margin: Optional[float] = None,
        advantage_type: Optional[str] = None,
        threshold: float = 0.5,
    ):
        self.goal_colors = list(goal_colors)
        self.grid_size = grid_size
        self.hidden_dim = hidden_dim
        self.deliberation_cost = deliberation_cost
        self.advantage_type = advantage_type
        self.threshold = float(threshold)
        # Training provenance, written into the checkpoint by save().
        self.train_seed = seed
        self.train_tie_margin = tie_margin
        self.training_estimator = self.SCIENTIFIC_TRAINING_ESTIMATOR
        self.source_checkpoints = None
        self.training_config = None
        self.device = _safe_device(device)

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
        return prob > self.threshold

    def train_step(
        self,
        features_list: List[np.ndarray],
        actions_list: List[int],
        advantages_list: List[float],
        balance_mismatch: bool = False,
    ) -> float:
        """Perform one on-policy Bernoulli score-function update.

        The caller supplies the advantage of each sampled action and must use a
        fresh trajectory collected under this unchanged network.  Replay data
        require behavior probabilities and importance correction.
        """
        if not features_list:
            return 0.0

        x_t = torch.tensor(np.array(features_list), dtype=torch.float32, device=self.device)
        a_t = torch.tensor(np.array(actions_list), dtype=torch.float32, device=self.device)
        adv_t = torch.tensor(np.array(advantages_list), dtype=torch.float32, device=self.device)

        logits = self.network(x_t)
        # BCE(logit, action) is -log pi(action | state), so minimizing BCE * A
        # is the standard score-function objective -log(pi) * advantage.
        bce_loss = F.binary_cross_entropy_with_logits(logits, a_t, reduction="none")
        step_losses = bce_loss * adv_t

        if balance_mismatch and len(x_t) > 1:
            mismatch_mask = (x_t[:, -1] > 0.5)
            has_mismatch = mismatch_mask.any()
            has_normal = (~mismatch_mask).any()
            if has_mismatch and has_normal:
                loss_m = step_losses[mismatch_mask].mean()
                loss_nm = step_losses[~mismatch_mask].mean()
                policy_loss = 0.5 * loss_m + 0.5 * loss_nm
            else:
                policy_loss = step_losses.mean()
        else:
            policy_loss = step_losses.mean()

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
            "hidden_dim": self.hidden_dim,
            "goal_colors": self.goal_colors,
            "grid_size": self.grid_size,
            "deliberation_cost": self.deliberation_cost,
            "advantage_type": self.advantage_type,
            "threshold": self.threshold,
            "seed": self.train_seed,
            "tie_margin": self.train_tie_margin,
            "training_estimator": self.training_estimator,
            "source_checkpoints": self.source_checkpoints,
            "training_config": self.training_config,
        }, path)

    def load(self, path: str) -> None:
        """Load model weights and restored trained configuration.

        ``deliberation_cost`` and ``advantage_type`` are properties of the
        trained network, not of the caller, so they are restored from the
        checkpoint; a mismatch with the constructor arguments is reported
        because it usually means a checkpoint is being displayed under the
        wrong label.  Fields absent from older checkpoints keep the constructor
        values.
        """
        try:
            data = torch.load(path, map_location=self.device)
        except Exception:
            data = torch.load(path, map_location="cpu")
        saved_grid_size = data.get("grid_size")
        if saved_grid_size is not None and int(saved_grid_size) != self.grid_size:
            raise ValueError(
                f"Learned-termination checkpoint {path} was trained with "
                f"grid_size={saved_grid_size}, but this strategy uses "
                f"grid_size={self.grid_size}."
            )
        saved_colors = data.get("goal_colors")
        if saved_colors is not None and list(saved_colors) != self.goal_colors:
            raise ValueError(
                f"Learned-termination checkpoint {path} was trained on goal_colors="
                f"{list(saved_colors)} but this strategy uses {self.goal_colors}. "
                "Retrain the termination model for the current palette."
            )
        saved_input_dim = data.get("input_dim")
        if saved_input_dim is not None and int(saved_input_dim) != self.input_dim:
            raise ValueError(
                f"Learned-termination checkpoint {path} expects input_dim="
                f"{saved_input_dim}, but the current feature extractor produces "
                f"{self.input_dim}."
            )
        saved_hidden_dim = data.get("hidden_dim")
        if saved_hidden_dim is not None and int(saved_hidden_dim) != self.hidden_dim:
            raise ValueError(
                f"Learned-termination checkpoint {path} uses hidden_dim="
                f"{saved_hidden_dim}, but this strategy was constructed with "
                f"hidden_dim={self.hidden_dim}."
            )
        self.network.load_state_dict(data["network"])
        saved_cost = data.get("deliberation_cost")
        if saved_cost is not None and abs(float(saved_cost) - float(self.deliberation_cost)) > 1e-9:
            print(
                f"[LearnedTermination] checkpoint {path} was trained with "
                f"deliberation_cost={saved_cost:g}; overriding the requested "
                f"{self.deliberation_cost:g} so the label matches the model."
            )
            self.deliberation_cost = float(saved_cost)
        if data.get("advantage_type") is not None:
            self.advantage_type = data["advantage_type"]
        if data.get("threshold") is not None:
            self.threshold = float(data["threshold"])
        if data.get("seed") is not None:
            self.train_seed = data["seed"]
        if data.get("tie_margin") is not None:
            self.train_tie_margin = data["tie_margin"]
        self.training_estimator = data.get(
            "training_estimator", "legacy_unknown"
        )
        self.source_checkpoints = data.get("source_checkpoints")
        self.training_config = data.get("training_config")
        self._trained = True
