"""
Meta-policy: policy over options π_Ω(o | s).

The meta-policy selects which option to execute next after the previous
option terminates. Includes:
1. GreedyMetaPolicy: Direct 1-to-1 option selection for single goals.
2. SMDPMetaPolicyDQN: Learned SMDP Q-network for multi-item order fulfillment.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Sequence, Tuple
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from hrl_termination.envs.dynamic_goal_env import GOAL_COLORS
from hrl_termination.options.base_option import Option


class MetaPolicy(ABC):
    """Abstract base class for the policy over options."""

    @abstractmethod
    def select_option(
        self,
        state: dict,
        current_goal: str,
        available_options: Dict[str, Option],
    ) -> Option:
        """Select an option to execute."""


class GreedyMetaPolicy(MetaPolicy):
    """
    Greedy meta-policy: selects the option matching the current goal or first unfulfilled item.
    """

    def select_option(
        self,
        state: dict,
        current_goal: str,
        available_options: Dict[str, Option],
    ) -> Option:
        """Select the option that targets the current goal."""
        unfulfilled = state.get("unfulfilled_order", [])
        target = current_goal
        if unfulfilled and (target not in unfulfilled or target not in available_options):
            for candidate in unfulfilled:
                if candidate in available_options:
                    target = candidate
                    break

        if target in available_options:
            option = available_options[target]
            option.reset()
            return option

        first_option = next(iter(available_options.values()))
        first_option.reset()
        return first_option


def extract_smdp_features(state: dict, goal_colors: Sequence[str] = GOAL_COLORS, grid_size: int = 13) -> np.ndarray:
    """Extract a compact normalised feature vector for the SMDP meta-policy."""
    agent_pos = state.get("agent_pos", (1, 1))
    norm = max(1, grid_size - 1)
    
    # Agent position
    feats = [agent_pos[0] / norm, agent_pos[1] / norm]
    
    # Agent direction (one-hot 4)
    dir_onehot = [0.0] * 4
    agent_dir = state.get("agent_dir", 0)
    if 0 <= agent_dir < 4:
        dir_onehot[agent_dir] = 1.0
    feats.extend(dir_onehot)
    
    # Room one-hot
    room_onehot = [0.0] * 4
    room_names = ["top_left", "top_right", "bottom_left", "bottom_right"]
    agent_room = state.get("agent_room")
    if agent_room in room_names:
        room_onehot[room_names.index(agent_room)] = 1.0
    feats.extend(room_onehot)
    
    unfulfilled = state.get("unfulfilled_order", [])
    key_pos_map = state.get("key_positions", {})
    
    for c in goal_colors:
        # Is this item in the remaining order?
        is_unfulfilled = 1.0 if c in unfulfilled else 0.0
        # Is this item available on the floor?
        if c in key_pos_map:
            kp = key_pos_map[c]
            rel_x = (kp[0] - agent_pos[0]) / norm
            rel_y = (kp[1] - agent_pos[1]) / norm
            key_on_floor = 1.0
        else:
            rel_x, rel_y, key_on_floor = 0.0, 0.0, 0.0
        feats.extend([is_unfulfilled, rel_x, rel_y, key_on_floor])
        
    return np.array(feats, dtype=np.float32)


class SMDPMetaQNetwork(nn.Module):
    """Q-network over options Q(s, o)."""

    def __init__(self, input_dim: int, num_options: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_options),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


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


class SMDPMetaPolicyDQN(MetaPolicy):
    """
    Learned SMDP Q-learning policy over options for multi-item order fulfillment.
    """

    def __init__(
        self,
        goal_colors: Sequence[str] = GOAL_COLORS,
        grid_size: int = 13,
        hidden_dim: int = 128,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.01,
        epsilon: float = 0.1,
        seed: Optional[int] = None,
        device: str = "cpu",
    ):
        self.goal_colors = list(goal_colors)
        self.num_options = len(self.goal_colors)
        self.grid_size = grid_size
        self.gamma = gamma
        self.tau = tau
        self.epsilon = epsilon
        self.device = _safe_device(device)
        # Keep exploration and replay sampling local to this policy.  Besides
        # making runs reproducible, this prevents evaluation or another agent
        # in the same process from perturbing training exploration.
        self.rng = random.Random(seed)
        if seed is not None:
            torch.manual_seed(seed)

        dummy_feat = extract_smdp_features({"agent_pos": (1, 1)}, self.goal_colors, self.grid_size)
        self.input_dim = len(dummy_feat)

        self.q_net = SMDPMetaQNetwork(self.input_dim, self.num_options, hidden_dim).to(self.device)
        self.target_net = SMDPMetaQNetwork(self.input_dim, self.num_options, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=learning_rate)
        self.replay_buffer = deque(maxlen=50_000)

    def get_valid_mask(self, state: dict) -> np.ndarray:
        """Mask options for items not in unfulfilled order or not on floor."""
        unfulfilled = state.get("unfulfilled_order", [])
        key_pos = state.get("key_positions", {})
        mask = np.zeros(self.num_options, dtype=bool)
        for i, c in enumerate(self.goal_colors):
            if c in unfulfilled and c in key_pos:
                mask[i] = True
        if not mask.any():
            mask[:] = True  # fallback: allow all
        return mask

    def select_option_index(self, state: dict, eval_mode: bool = False) -> int:
        """Select an option index using epsilon-greedy over valid options."""
        mask = self.get_valid_mask(state)
        valid_indices = np.where(mask)[0]

        if not eval_mode and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid_indices.tolist()))

        features = extract_smdp_features(state, self.goal_colors, self.grid_size)
        feat_t = torch.tensor(features, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.q_net(feat_t).squeeze(0).cpu().numpy()
            q_vals[~mask] = -1e9
            return int(np.argmax(q_vals))

    def select_option(
        self,
        state: dict,
        current_goal: str,
        available_options: Dict[str, Option],
    ) -> Option:
        """Select Option instance for environment execution."""
        opt_idx = self.select_option_index(state, eval_mode=True)
        chosen_color = self.goal_colors[opt_idx]
        if chosen_color in available_options:
            opt = available_options[chosen_color]
            opt.reset()
            return opt
        first_opt = next(iter(available_options.values()))
        first_opt.reset()
        return first_opt

    def store_transition(
        self,
        state: dict,
        option_idx: int,
        smdp_reward: float,
        next_state: dict,
        done: bool,
        steps: int,
    ) -> None:
        """Store an SMDP macro-step transition (s, o, R, s', done, k)."""
        s_feat = extract_smdp_features(state, self.goal_colors, self.grid_size)
        s_next_feat = extract_smdp_features(next_state, self.goal_colors, self.grid_size)
        next_mask = self.get_valid_mask(next_state)
        self.replay_buffer.append((s_feat, option_idx, smdp_reward, s_next_feat, done, steps, next_mask))

    def update(self, batch_size: int = 64) -> Optional[float]:
        """Perform one SMDP Bellman Q-learning update."""
        if len(self.replay_buffer) < batch_size:
            return None

        batch = self.rng.sample(self.replay_buffer, batch_size)
        s_b, o_b, r_b, s_next_b, done_b, steps_b, next_mask_b = zip(*batch)

        s_t = torch.tensor(np.array(s_b), dtype=torch.float32, device=self.device)
        o_t = torch.tensor(o_b, dtype=torch.long, device=self.device).unsqueeze(1)
        r_t = torch.tensor(r_b, dtype=torch.float32, device=self.device).unsqueeze(1)
        s_next_t = torch.tensor(np.array(s_next_b), dtype=torch.float32, device=self.device)
        done_t = torch.tensor(done_b, dtype=torch.float32, device=self.device).unsqueeze(1)
        steps_t = torch.tensor(steps_b, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Current Q(s, o)
        q_current = self.q_net(s_t).gather(1, o_t)

        # SMDP target: R + (1 - done) * gamma^k * max_o' Q_target(s', o')
        with torch.no_grad():
            q_next_all = self.target_net(s_next_t)
            # Apply mask to invalid next options
            for i, mask in enumerate(next_mask_b):
                inv_mask = torch.tensor(~mask, dtype=torch.bool, device=self.device)
                q_next_all[i, inv_mask] = -1e9
            # Double DQN: select the next option with the online network and
            # evaluate it with the target network.  This materially reduces
            # over-estimation when the reward is sparse (as it is here).
            q_next_online = self.q_net(s_next_t)
            for i, mask in enumerate(next_mask_b):
                inv_mask = torch.tensor(~mask, dtype=torch.bool, device=self.device)
                q_next_online[i, inv_mask] = -1e9
            next_option = q_next_online.argmax(dim=1, keepdim=True)
            max_q_next = q_next_all.gather(1, next_option)
            discount = torch.pow(self.gamma, steps_t)
            target = r_t + (1.0 - done_t) * discount * max_q_next

        loss = F.smooth_l1_loss(q_current, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Polyak soft update
        for p, p_t in zip(self.q_net.parameters(), self.target_net.parameters()):
            p_t.data.copy_(self.tau * p.data + (1.0 - self.tau) * p_t.data)

        return float(loss.item())

    def save(self, path: str) -> None:
        """Save model checkpoint."""
        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "input_dim": self.input_dim,
            "num_options": self.num_options,
            "goal_colors": self.goal_colors,
            "grid_size": self.grid_size,
        }, path)

    def load(self, path: str) -> None:
        """Load model checkpoint."""
        try:
            data = torch.load(path, map_location=self.device)
        except Exception:
            data = torch.load(path, map_location="cpu")
        saved_colors = data.get("goal_colors")
        if saved_colors is not None and list(saved_colors) != self.goal_colors:
            raise ValueError(
                f"Meta-policy checkpoint {path} was trained on goal_colors="
                f"{list(saved_colors)} but this policy uses {self.goal_colors}. "
                "Retrain the meta-policy for the current palette."
            )
        self.q_net.load_state_dict(data["q_net"])
        self.target_net.load_state_dict(data["target_net"])
