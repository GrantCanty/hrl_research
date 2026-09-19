"""Goal-conditioned Double DQN for learned navigation options.

The network is shared by all ``NavigateTo(colour)`` options.  The option
target is part of the input, so one model learns the family of policies
``pi(a | s, target)`` rather than one hard-coded planner per colour.

Research assumption (to revisit): Double DQN is currently used because this
environment has a small, discrete action space.  It is infrastructure for the
termination study, not a claimed contribution; compare it with alternatives
(for example tabular Q-learning or PPO) before finalising the methodology.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Deque, Dict, Iterable, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hrl_termination.agents.shaping import FEATURE_STRATEGIES, compute_navigation_features


# MiniGrid's drop action is necessary for recovery after an exploratory
# wrong-key pickup.  Leaving it out makes such states irrecoverable.
NAVIGATION_ACTIONS = (0, 1, 2, 3, 4)  # left, right, forward, pick_up, drop
_DIRECTION_VECTORS = ((1, 0), (0, 1), (-1, 0), (0, -1))
LAYOUT_NAMES = ("open", "four_rooms")
STATE_ENCODING_VERSION = "v6_action_history_live_keys"
PREVIOUS_STATE_ENCODING_VERSION = "v5_live_key_positions"
LEGACY_STATE_ENCODING_VERSION = "v4_walkability_layout_door_coordinates"
HISTORIC_STATE_ENCODING_VERSION = "v3_walkability_layout_aux_features"


class QNetwork(nn.Module):
    def __init__(self, input_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """Dueling Q-Network (Wang et al., 2016).

    Decouples state value V(s) from state-dependent action advantages A(s, a):
    Q(s, a) = V(s) + (A(s, a) - mean_{a'} A(s, a'))
    """

    def __init__(self, input_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_net(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        return values + (advantages - advantages.mean(dim=-1, keepdim=True))


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    optimal_action_mask: np.ndarray | None = None
    next_valid_action_mask: np.ndarray | None = None


def checkpoint_goal_colors(
    agent: "GoalConditionedDQN", requested_num_keys: int | None = None
) -> list[str]:
    """Return the palette a primitive checkpoint was trained on.

    The checkpoint is the authority: its ``goal_names`` fix both the colours
    and how many keys the environment must contain. ``requested_num_keys`` is
    accepted only when it agrees, so an old four-colour checkpoint cannot be
    silently run on a six-key environment it has no inputs for.
    """
    colors = list(agent.goal_names)
    if requested_num_keys is not None and requested_num_keys != len(colors):
        raise ValueError(
            f"--num_keys {requested_num_keys} disagrees with the DQN checkpoint, "
            f"which was trained on {len(colors)} keys ({colors}). Drop --num_keys "
            "to use the checkpoint's palette, or load a matching checkpoint."
        )
    return colors


def valid_action_mask(state: Dict) -> np.ndarray:
    """Return legal primitive actions using only observable grid state."""
    mask = np.zeros(len(NAVIGATION_ACTIONS), dtype=bool)
    mask[0:2] = True  # Turning is always legal.
    x, y = state["agent_pos"]
    dx, dy = _DIRECTION_VECTORS[int(state["agent_dir"])]
    front = (x + dx, y + dy)
    walkable = state["walkable"]
    in_bounds = 0 <= front[0] < walkable.shape[0] and 0 <= front[1] < walkable.shape[1]
    key_cells = state.get("key_cells", state["key_positions"])
    front_has_key = front in key_cells.values()
    front_is_empty = in_bounds and bool(walkable[front]) and not front_has_key
    carrying = state.get("carrying")
    mask[2] = front_is_empty
    mask[3] = carrying is None and front_has_key
    mask[4] = carrying is not None and front_is_empty
    return mask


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


class GoalConditionedDQN:
    """A small replay-buffer Double DQN with a portable checkpoint format."""

    def __init__(
        self, goal_names: Iterable[str], grid_size: int, *, hidden_dim: int = 128,
        learning_rate: float = 1e-3, gamma: float = 0.99, seed: int = 0,
        device: str | None = None, feature_strategy: str = "none",
        auxiliary_oracle_loss_weight: float = 0.0,
        auxiliary_margin: float = 0.1,
        replay_capacity: int = 50_000, replay_warmup: int = 64,
        successful_replay_fraction: float = 0.0,
        include_previous_action: bool = True,
        dueling: bool = False,
    ):
        self.goal_names = list(goal_names)
        self.grid_size = grid_size
        self.gamma = gamma
        self.include_previous_action = include_previous_action
        self.dueling = dueling
        if auxiliary_oracle_loss_weight < 0.0:
            raise ValueError("auxiliary_oracle_loss_weight must be non-negative")
        if auxiliary_margin < 0.0:
            raise ValueError("auxiliary_margin must be non-negative")
        if replay_capacity <= 0:
            raise ValueError("replay_capacity must be positive")
        if replay_warmup < 0 or replay_warmup > replay_capacity:
            raise ValueError("replay_warmup must be between 0 and replay_capacity")
        if not 0.0 <= successful_replay_fraction < 1.0:
            raise ValueError("successful_replay_fraction must be in [0, 1)")
        self.auxiliary_oracle_loss_weight = auxiliary_oracle_loss_weight
        # The trainer flips this off while exploration is still near-random:
        # on random-walk data three headings in four label a turn as optimal,
        # and the ranking loss then pins the greedy policy into turning in place.
        self.auxiliary_active: bool = True
        self.auxiliary_gate_epsilon: float | None = None
        # How far an oracle-optimal action must outrank every non-optimal one
        # in the ranking loss. Too small a margin leaves the top actions
        # effectively tied, which is what produces deterministic action cycles
        # at doorways.
        self.auxiliary_margin = auxiliary_margin
        self.replay_capacity = replay_capacity
        self.replay_warmup = replay_warmup
        self.successful_replay_fraction = successful_replay_fraction
        if feature_strategy not in FEATURE_STRATEGIES:
            raise ValueError(
                f"Unknown feature strategy: {feature_strategy}. "
                f"Available: {FEATURE_STRATEGIES}"
            )
        self.feature_strategy = feature_strategy
        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        # Greedy action selection resolves near-ties randomly when
        # ``tie_margin`` > 0: every legal action whose Q-value lies within
        # ``tie_margin`` of the best one is an equally acceptable choice.  With
        # a plain argmax the lowest action index always wins, so a state whose
        # top actions are (nearly) tied yields the same action every visit and
        # the policy can circle for ever at a doorway.  The tie RNG is separate
        # from the training RNG so enabling it never changes exploration or
        # replay sampling.
        # Measured on the 13x13 four-rooms multi-item task: 0.05 cuts flat-RL
        # timeouts 25% -> 9.5% and mean steps 95 -> 75 with no change on the
        # single-goal task; 0.2 and above swallow real preferences and collapse
        # success.  Callers enable it via set_tie_breaking().
        self.tie_margin: float = 0.0
        self.tie_rng = random.Random(seed + 1)
        # These tiny MLP batches run substantially faster and reproducibly on
        # one CPU thread than under a large BLAS thread pool.
        torch.set_num_threads(1)
        self.device = _safe_device(device)
        # Agent position (2), direction (4), wall/layout map (grid_size²),
        # layout identifier (2), every key position + presence (3K), carrying
        # (K+1), requested target (K), doorway/aux features, and optional action history (5).
        self.feature_dim = {
            "none": 0,
            "doors_all4": 8,
            "doors_correct": 2,
            "doors_all4_distances": 4,
            "doors_correct_distance": 1,
        }[feature_strategy]
        prev_act_dim = len(NAVIGATION_ACTIONS) if include_previous_action else 0
        self.input_dim = (
            2 + 4 + grid_size * grid_size + len(LAYOUT_NAMES)
            + 3 * len(self.goal_names) + len(self.goal_names) + 1
            + len(self.goal_names)
            + self.feature_dim
            + prev_act_dim
        )
        net_cls = DuelingQNetwork if self.dueling else QNetwork
        self.online = net_cls(self.input_dim, len(NAVIGATION_ACTIONS), hidden_dim).to(self.device)
        self.target = net_cls(self.input_dim, len(NAVIGATION_ACTIONS), hidden_dim).to(self.device)
        self.sync_target()
        optimizer_parameters: list[nn.Parameter] = list(self.online.parameters())
        self._optimizer_parameters = optimizer_parameters
        self.optimizer = torch.optim.Adam(optimizer_parameters, lr=learning_rate)
        self.replay: Deque[Transition] = deque(maxlen=replay_capacity)
        successful_capacity = max(1, int(replay_capacity * successful_replay_fraction))
        self.successful_replay: Deque[Transition] = deque(maxlen=successful_capacity)
        self.updates = 0
        self.last_update_metrics: Dict[str, float | int | None] = {}
        # Populated by the training helpers.  Keeping this on the agent makes
        # the training result available to experiment launchers without
        # changing their established return type.
        self.training_metrics: Dict[str, Any] = {}

    def encode(self, state: Dict, target_goal: str) -> np.ndarray:
        """Encode only observable grid facts and the selected option target."""
        scale = max(1, self.grid_size - 1)
        agent_x, agent_y = state["agent_pos"]
        features = [agent_x / scale, agent_y / scale]
        features.extend(float(state["agent_dir"] == direction) for direction in range(4))
        walkable = state["walkable"].astype(np.float32).flatten()
        if walkable.size != self.grid_size * self.grid_size:
            raise ValueError(
                "State walkability shape does not match the DQN checkpoint grid_size."
            )
        features.extend(walkable)
        layout = state.get("layout", "open")
        if layout not in LAYOUT_NAMES:
            raise ValueError(f"Unsupported layout for DQN encoding: {layout}")
        features.extend(float(layout == name) for name in LAYOUT_NAMES)
        # Use live cells rather than original placements so pickup/drop
        # recovery states remain Markov and replay deduplication is sound.
        positions = state.get("key_cells", state["key_positions"])
        for colour in self.goal_names:
            pos = positions.get(colour)
            if pos is None:
                features.extend((0.0, 0.0, 0.0))
            else:
                features.extend((pos[0] / scale, pos[1] / scale, 1.0))
        carrying = state.get("carrying")
        features.extend(float(carrying == colour) for colour in self.goal_names)
        features.append(float(carrying is None))
        features.extend(float(target_goal == colour) for colour in self.goal_names)
        features.extend(
            compute_navigation_features(
                state, target_goal, self.feature_strategy, self.grid_size
            )
        )
        if self.include_previous_action:
            prev_act = state.get("prev_action")
            if prev_act is None:
                features.extend([0.0] * len(NAVIGATION_ACTIONS))
            else:
                features.extend(float(prev_act == a) for a in NAVIGATION_ACTIONS)
        return np.asarray(features, dtype=np.float32)

    def act(self, state: Dict, target_goal: str, epsilon: float = 0.0) -> int:
        # A greedy evaluation must not advance the training RNG.  Otherwise,
        # merely enabling periodic evaluation changes subsequent exploration
        # actions and replay-buffer samples.
        valid_mask = valid_action_mask(state)
        valid_actions = [
            action for action, is_valid in zip(NAVIGATION_ACTIONS, valid_mask)
            if is_valid
        ]
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return self.rng.choice(valid_actions)
        features = torch.from_numpy(self.encode(state, target_goal)).to(self.device)
        with torch.no_grad():
            q_values = self.online(features).cpu().numpy()
        q_values[~valid_mask] = -1e9
        if self.tie_margin > 0.0:
            best = float(np.max(q_values))
            tied = [
                action for action in valid_actions
                if q_values[action] >= best - self.tie_margin
            ]
            if len(tied) > 1:
                return int(self.tie_rng.choice(tied))
        return int(np.argmax(q_values))

    def set_tie_breaking(self, margin: float, seed: int | None = None) -> None:
        """Enable random tie-breaking among near-equal Q-values.

        ``margin`` is in Q-value units; 0 restores the deterministic argmax.
        Passing ``seed`` reseeds the tie RNG so paired evaluations reproduce.
        """
        if margin < 0.0:
            raise ValueError("tie margin must be non-negative")
        self.tie_margin = float(margin)
        if seed is not None:
            self.tie_rng = random.Random(seed)

    def action_values(self, state: Dict, target_goal: str) -> np.ndarray:
        """Return unmasked online-network Q-values without advancing RNG state."""
        encoded = torch.from_numpy(self.encode(state, target_goal)).to(
            self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online(encoded).squeeze(0)
        return q_values.detach().cpu().numpy()

    def add(self, transition: Transition) -> None:
        self.replay.append(transition)
        if transition.done:
            self.successful_replay.append(transition)

    def retain_successful_episode(self, transitions: Sequence[Transition]) -> None:
        """Retain a protected copy of a successful trajectory for sampling."""
        if self.successful_replay_fraction > 0.0:
            self.successful_replay.extend(transitions)

    def _sample_batch(self, batch_size: int) -> list[Transition]:
        successful_count = min(
            int(round(batch_size * self.successful_replay_fraction)),
            len(self.successful_replay),
        )
        general_count = batch_size - successful_count
        batch = self.rng.sample(self.replay, general_count)
        if successful_count:
            batch.extend(self.rng.sample(self.successful_replay, successful_count))
            self.rng.shuffle(batch)
        return batch

    def update(self, batch_size: int = 64) -> float | None:
        if len(self.replay) < max(batch_size, self.replay_warmup):
            return None
        batch = self._sample_batch(batch_size)
        states = torch.as_tensor(np.stack([item.state for item in batch]), device=self.device)
        actions = torch.as_tensor([item.action for item in batch], device=self.device).unsqueeze(1)
        rewards = torch.as_tensor([item.reward for item in batch], dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(np.stack([item.next_state for item in batch]), device=self.device)
        dones = torch.as_tensor([item.done for item in batch], dtype=torch.float32, device=self.device)
        all_q_values = self.online(states)
        q_values = all_q_values.gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_valid_masks = torch.as_tensor(
                np.stack([
                    item.next_valid_action_mask
                    if item.next_valid_action_mask is not None
                    else np.ones(len(NAVIGATION_ACTIONS), dtype=bool)
                    for item in batch
                ]),
                dtype=torch.bool,
                device=self.device,
            )
            next_online_q = self.online(next_states).masked_fill(
                ~next_valid_masks, float("-inf")
            )
            next_actions = next_online_q.argmax(dim=1, keepdim=True)
            next_q = self.target(next_states).gather(1, next_actions).squeeze(1)
            target = rewards + self.gamma * (1.0 - dones) * next_q
        td_loss = F.smooth_l1_loss(q_values, target)
        auxiliary_loss: torch.Tensor | None = None
        auxiliary_examples = 0
        if self.auxiliary_oracle_loss_weight > 0.0 and self.auxiliary_active:
            masks = torch.as_tensor(
                np.stack([
                    item.optimal_action_mask
                    if item.optimal_action_mask is not None
                    else np.zeros(len(NAVIGATION_ACTIONS), dtype=bool)
                    for item in batch
                ]),
                dtype=torch.bool,
                device=self.device,
            )
            labelled = masks.any(dim=1)
            auxiliary_examples = int(labelled.sum().item())
            if auxiliary_examples:
                # Require at least one oracle-optimal action to outrank every
                # non-optimal action.  Taking a max over the optimal set keeps
                # equally short left/right choices interchangeable.
                labelled_q = all_q_values[labelled]
                labelled_masks = masks[labelled]
                best_optimal = labelled_q.masked_fill(
                    ~labelled_masks, float("-inf")
                ).max(dim=1).values
                best_non_optimal = labelled_q.masked_fill(
                    labelled_masks, float("-inf")
                ).max(dim=1).values
                auxiliary_loss = F.relu(
                    best_non_optimal + self.auxiliary_margin - best_optimal
                ).mean()
        loss = td_loss
        if auxiliary_loss is not None:
            loss = loss + self.auxiliary_oracle_loss_weight * auxiliary_loss
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self._optimizer_parameters, 10.0)
        self.optimizer.step()
        self.updates += 1
        self.last_update_metrics = {
            "total_loss": float(loss.item()),
            "td_loss": float(td_loss.item()),
            "auxiliary_loss": (
                float(auxiliary_loss.item()) if auxiliary_loss is not None else None
            ),
            "auxiliary_examples": auxiliary_examples,
        }
        return float(loss.item())

    def sync_target(self, tau: float = 1.0) -> None:
        """Move target parameters toward online parameters.

        ``tau=1`` retains a hard copy.  Smaller values perform a Polyak
        update, avoiding abrupt jumps in the bootstrapped learning target.
        """
        if not 0.0 < tau <= 1.0:
            raise ValueError("target update tau must be in (0, 1]")
        if tau == 1.0:
            self.target.load_state_dict(self.online.state_dict())
            return
        with torch.no_grad():
            for target_parameter, online_parameter in zip(
                self.target.parameters(), self.online.parameters()
            ):
                target_parameter.lerp_(online_parameter, tau)

    def save(self, path: str | Path, metadata: Dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        hidden_dim = (
            self.online.feature_net[0].out_features
            if self.dueling
            else self.online.net[0].out_features
        )
        encoding_version = (
            STATE_ENCODING_VERSION if self.include_previous_action else PREVIOUS_STATE_ENCODING_VERSION
        )
        checkpoint = {
            "goal_names": self.goal_names, "grid_size": self.grid_size,
            "input_dim": self.input_dim, "hidden_dim": hidden_dim,
            "dueling": self.dueling,
            "online": self.online.state_dict(),
            "target": self.target.state_dict(), "updates": self.updates,
            "action_count": len(NAVIGATION_ACTIONS),
            "feature_strategy": self.feature_strategy,
            "auxiliary_oracle_loss_weight": self.auxiliary_oracle_loss_weight,
            "auxiliary_loss_type": "tie_aware_q_margin",
            "auxiliary_margin": self.auxiliary_margin,
            "auxiliary_gate_epsilon": self.auxiliary_gate_epsilon,
            "replay_capacity": self.replay_capacity,
            "replay_warmup": self.replay_warmup,
            "successful_replay_fraction": self.successful_replay_fraction,
            "gamma": self.gamma,
            "include_previous_action": self.include_previous_action,
            "state_encoding_version": encoding_version,
        }
        if metadata is not None:
            checkpoint["training_metadata"] = metadata
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> "GoalConditionedDQN":
        target_device = _safe_device(device)
        try:
            checkpoint = torch.load(Path(path), map_location=target_device, weights_only=True)
        except Exception:
            target_device = torch.device("cpu")
            checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        encoding_version = checkpoint.get("state_encoding_version")
        if encoding_version not in {
            STATE_ENCODING_VERSION,
            PREVIOUS_STATE_ENCODING_VERSION,
            LEGACY_STATE_ENCODING_VERSION,
            HISTORIC_STATE_ENCODING_VERSION,
        }:
            raise ValueError(
                "Checkpoint uses an incompatible state/feature encoding. "
                "Retrain the navigation DQN."
            )
        dueling = checkpoint.get("dueling", False)
        if "advantage_stream.2.bias" in checkpoint["online"]:
            dueling = True
            action_count = checkpoint.get("action_count", checkpoint["online"]["advantage_stream.2.bias"].numel())
            hidden_dim = checkpoint.get("hidden_dim", checkpoint["online"]["feature_net.0.weight"].shape[0])
        else:
            action_count = checkpoint.get("action_count", checkpoint["online"]["net.4.bias"].numel())
            hidden_dim = checkpoint.get("hidden_dim", checkpoint["online"]["net.0.weight"].shape[0])
        if action_count != len(NAVIGATION_ACTIONS):
            raise ValueError(
                f"Checkpoint has {action_count} actions but this policy requires "
                f"{len(NAVIGATION_ACTIONS)}. Retrain the navigation DQN."
            )
        feature_strategy = checkpoint.get("feature_strategy", "none")
        if encoding_version == HISTORIC_STATE_ENCODING_VERSION:
            base_input_dim = (
                2 + 4 + checkpoint["grid_size"] ** 2 + len(LAYOUT_NAMES)
                + 3 * len(checkpoint["goal_names"]) + len(checkpoint["goal_names"])
                + 1 + len(checkpoint["goal_names"])
            )
            saved_input_dim = checkpoint["input_dim"]
            if feature_strategy == "doors_all4" and saved_input_dim == base_input_dim + 4:
                feature_strategy = "doors_all4_distances"
            elif feature_strategy == "doors_correct" and saved_input_dim == base_input_dim + 1:
                feature_strategy = "doors_correct_distance"
        include_previous_action = checkpoint.get(
            "include_previous_action",
            encoding_version == STATE_ENCODING_VERSION,
        )
        agent = cls(
            checkpoint["goal_names"], checkpoint["grid_size"], hidden_dim=hidden_dim,
            gamma=checkpoint.get("gamma", 0.99), device=str(target_device),
            feature_strategy=feature_strategy,
            auxiliary_oracle_loss_weight=checkpoint.get(
                "auxiliary_oracle_loss_weight", 0.0
            ),
            auxiliary_margin=checkpoint.get("auxiliary_margin", 0.1),
            replay_capacity=checkpoint.get("replay_capacity", 50_000),
            replay_warmup=checkpoint.get("replay_warmup", 64),
            successful_replay_fraction=checkpoint.get(
                "successful_replay_fraction", 0.0
            ),
            include_previous_action=include_previous_action,
            dueling=dueling,
        )
        agent.online.load_state_dict(checkpoint["online"])
        agent.target.load_state_dict(checkpoint.get("target", checkpoint["online"]))
        agent.updates = checkpoint.get("updates", 0)
        agent.online.eval()
        return agent
