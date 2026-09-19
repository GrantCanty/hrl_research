#!/usr/bin/env python3
"""
Train the Learned Option Termination Controller β_θ(s, o, order) under deliberation costs.

ζ (``--deliberation_cost``) is in PRIMITIVE ACTIONS: how many actions switching
must save before it is worth switching.  This is the same unit the value-based
and deliberation-cost strategies use, so ζ is comparable across all of them.

Two ways to score a termination decision, selected with ``--advantage``:

``distance`` (default)
    ``A_switch = multi_item_switch_gain(s, o, order) − ζ``, an approximate
    primitive-action saving from abandoning the current option for the nearest
    other outstanding item.  Already in actions, so ζ subtracts directly.

``q``
    The Option-Critic SMDP advantage from the meta-policy's Q-values,
    ``A_switch = (V(s) − Q(s, o)) / 0.01 − ζ``.  The meta-policy's reward
    charges 0.01 per step, so dividing the Q-gap by that per-step cost converts
    reward units to steps before ζ is subtracted.  Without the conversion, ζ=2
    in reward units exceeds any gap two valid options can produce and β
    degenerates to "terminate iff the target is not in the order".

Usage:
    python scripts/train_learned_termination.py \
      --dqn_checkpoint checkpoints/primitive_dqns/primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt \
      --meta_checkpoint checkpoints/meta_policy/meta_policy_dqn.best.pt \
      --deliberation_cost 2.0 \
      --advantage distance \
      --episodes 2000 \
      --checkpoint_out checkpoints/learned_termination_zeta2.0.pt
"""

import argparse
import sys
from pathlib import Path
from collections import deque
import random
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.agents.goal_conditioned_dqn import (
    GoalConditionedDQN,
    checkpoint_goal_colors,
)
from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS
from hrl_termination.envs.multi_item_env import MultiItemEnv
from hrl_termination.logging.provenance import checkpoint_identity
from hrl_termination.options.meta_policy import SMDPMetaPolicyDQN, extract_smdp_features
from hrl_termination.options.rl_navigate_to import RLNavigateToOption
from hrl_termination.termination.learned import LearnedTermination
from hrl_termination.termination.value_based import multi_item_switch_gain

# The meta-policy's reward charges this much per primitive step, so it is the
# exchange rate between its Q-values and step counts.
META_STEP_COST = 0.01

# Both advantages are clipped to this many actions.  It bounds the gradient
# weight when a leg is unreachable or an option is irrecoverably obsolete
# (``multi_item_switch_gain`` returns infinity), and it is comfortably larger
# than any real action distance on a 13x13 grid.
MAX_ADVANTAGE_ACTIONS = 40.0


def switching_advantage(
    advantage_type: str,
    state: dict,
    chosen_color: str,
    unfulfilled: list,
    deliberation_cost: float,
    meta_policy: SMDPMetaPolicyDQN,
    goal_colors: list,
    device: str,
) -> float:
    """Return A_switch in primitive actions, clipped to a finite range.

    See the module docstring for the two definitions.
    """
    if advantage_type == "distance":
        gain = multi_item_switch_gain(state, chosen_color, unfulfilled)
        if gain is None:
            # No defensible alternative: switching only costs ζ.
            raw = -deliberation_cost
        else:
            raw = gain - deliberation_cost
    else:
        mask = meta_policy.get_valid_mask(state)
        feat_meta = extract_smdp_features(
            state, meta_policy.goal_colors, meta_policy.grid_size
        )
        with torch.no_grad():
            feat_m_t = torch.tensor(
                feat_meta, dtype=torch.float32, device=device
            ).unsqueeze(0)
            q_vals = meta_policy.q_net(feat_m_t).squeeze(0)
            valid_q = q_vals[mask]
            v_s = valid_q.max().item() if len(valid_q) > 0 else 0.0
            if chosen_color in unfulfilled:
                q_cur = q_vals[goal_colors.index(chosen_color)].item()
            else:
                q_cur = -1.0
        raw = (v_s - q_cur) / META_STEP_COST - deliberation_cost

    return float(
        np.clip(raw, -MAX_ADVANTAGE_ACTIONS, MAX_ADVANTAGE_ACTIONS)
    )


def evaluate_learned_termination(
    termination_model: LearnedTermination,
    meta_policy: SMDPMetaPolicyDQN,
    options_dict: dict,
    grid_size: int,
    layout: str,
    num_keys: int,
    key_placement: str,
    order_length: int,
    max_steps: int,
    num_eval_episodes: int = 40,
    base_seed: int = 300_000,
) -> tuple[float, float, float]:
    """Evaluate learned termination on dynamic goal change episodes."""
    successes = 0
    total_steps_list = []
    switches_list = []

    for ep in range(num_eval_episodes):
        seed = base_seed + ep
        goal_change_config = {
            "change_step_mode": "anchored",
            "anchor_fraction": 0.5,
            "severity": "conflicting" if ep % 2 == 0 else "decoy",
            "decoy_duration": 10,
        }
        env = MultiItemEnv(
            grid_size=grid_size,
            layout=layout,
            num_keys=num_keys,
            key_placement=key_placement,
            order_length=order_length,
            max_steps=max_steps,
            goal_change_config=goal_change_config,
            seed=seed,
        )
        first_color = meta_policy.goal_colors[0]
        if hasattr(options_dict[first_color].agent, "set_tie_breaking"):
            options_dict[first_color].agent.set_tie_breaking(
                getattr(termination_model, "train_tie_margin", 0.05) or 0.05,
                seed=seed,
            )
        obs, info = env.reset(seed=seed)
        state = env.get_grid_state()
        ep_steps = 0
        switches = 0
        done = False

        while not done and ep_steps < max_steps:
            opt_idx = meta_policy.select_option_index(state, eval_mode=True)
            chosen_color = meta_policy.goal_colors[opt_idx]
            active_option = options_dict[chosen_color]
            active_option.reset()

            while not done and ep_steps < max_steps:
                action = active_option.policy(state)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_steps += 1
                state = env.get_grid_state()
                done = terminated or truncated

                # 1. Natural option completion (collected the key / reached goal)
                if active_option.termination(state) >= 1.0:
                    break

                # 2. Check mismatch signal and learned termination
                unfulfilled = state.get("unfulfilled_order", [])
                current_external_goal = unfulfilled[0] if unfulfilled else chosen_color
                mismatch = 1.0 if chosen_color not in unfulfilled else 0.0

                should_term = termination_model.should_terminate(
                    state=state,
                    active_option=active_option,
                    current_goal=current_external_goal,
                    mismatch_signal=mismatch,
                    step_count=active_option.steps_executed,
                )

                if should_term:
                    switches += 1
                    break

        # Success is the rewarded order being complete; the announced order can
        # differ from it inside a decoy window.
        if len(state.get("true_unfulfilled_order", state.get("unfulfilled_order", []))) == 0:
            successes += 1
        total_steps_list.append(ep_steps)
        switches_list.append(switches)

    return (
        successes / num_eval_episodes,
        float(np.mean(total_steps_list)),
        float(np.mean(switches_list)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Learned Option Termination Policy.")
    parser.add_argument("--dqn_checkpoint", required=True)
    parser.add_argument("--meta_checkpoint", required=True)
    parser.add_argument("--deliberation_cost", type=float, default=2.0,
                        help="Switching cost ζ, in primitive actions.")
    parser.add_argument("--advantage", choices=["distance", "q"], default="distance",
                        help="Switching advantage: action-distance saving proxy "
                             "(default), or the meta-policy Q-gap converted to "
                             "steps by dividing by the 0.01 per-step reward cost.")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--layout", choices=["open", "four_rooms"], default="four_rooms")
    parser.add_argument(
        "--num_keys", type=int, default=None,
        help="Defaults to the primitive DQN checkpoint's own palette size; "
             "passing a value that disagrees with it is an error.",
    )
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help="'uniform' scatters the keys over free interior cells; 'rooms' "
             "reproduces the old one-key-per-room layout (max 4 keys).",
    )
    parser.add_argument("--order_length", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42,
                        help="Seeds every RNG this script uses; same arguments => identical checkpoint.")
    parser.add_argument("--tie_margin", type=float, default=0.05,
                        help="Primitive DQN near-tie margin (Q units), as in the benchmarks; 0 = argmax.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--balanced_loss", action="store_true", default=True,
        help="Balance policy loss 50/50 between mismatch and normal steps (default: True).",
    )
    parser.add_argument(
        "--no_balanced_loss", dest="balanced_loss", action="store_false",
        help="Use unweighted mean across all steps in an episode.",
    )
    parser.add_argument(
        "--conflicting_ratio", type=float, default=0.6,
        help="Fraction of training episodes with conflicting changes (default: 0.6).",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Termination probability decision threshold (default: 0.5).",
    )
    parser.add_argument("--checkpoint_out", default="checkpoints/learned_termination.pt")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("WARNING: CUDA was requested but torch.cuda.is_available() is False. Falling back to CPU.", file=sys.stderr)
        args.device = "cpu"
    elif args.device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        print("WARNING: MPS was requested but is not available. Falling back to CPU.", file=sys.stderr)
        args.device = "cpu"

    # Every source of randomness in this script derives from --seed: the
    # per-episode change schedule and severity, the Bernoulli termination
    # samples, and the
    # termination network's initial weights.  Environments and the primitive's
    # tie-breaking are seeded separately below.  Two runs with the same
    # arguments therefore produce identical checkpoints.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    # 1. Load low-level navigation DQN
    print(f"[1/3] Loading low-level primitive DQN from {args.dqn_checkpoint}...")
    primitive_agent = GoalConditionedDQN.load(args.dqn_checkpoint, device=args.device)
    primitive_agent.eval_mode = True
    # Same near-tie handling as evaluation, so the option behaviour the
    # termination model learns against is the one it will be evaluated with.
    primitive_agent.set_tie_breaking(args.tie_margin, seed=args.seed)

    goal_colors = checkpoint_goal_colors(primitive_agent, args.num_keys)
    num_keys = len(goal_colors)
    options_dict = {
        color: RLNavigateToOption(color, primitive_agent)
        for color in goal_colors
    }

    # 2. Load or initialize Meta-Policy
    meta_policy = SMDPMetaPolicyDQN(
        goal_colors=goal_colors,
        grid_size=args.grid_size,
        device=args.device,
    )
    if not Path(args.meta_checkpoint).is_file():
        raise FileNotFoundError(
            f"Meta-policy checkpoint not found: {args.meta_checkpoint}. "
            "Learned termination must not train against a random meta-policy."
        )
    print(f"[2/3] Loading Master Meta-Policy from {args.meta_checkpoint}...")
    meta_policy.load(args.meta_checkpoint)

    # 3. Initialize Learned Termination model.  Loading the primitive DQN
    # reseeds torch's global generator with its own seed, so reseed here to put
    # the termination network's initial weights under --seed.
    torch.manual_seed(args.seed)
    termination_model = LearnedTermination(
        goal_colors=goal_colors,
        grid_size=args.grid_size,
        deliberation_cost=args.deliberation_cost,
        lr=args.lr,
        device=args.device,
        advantage_type=args.advantage,
        seed=args.seed,
        tie_margin=args.tie_margin,
        threshold=args.threshold,
    )
    termination_model.source_checkpoints = {
        "primitive": checkpoint_identity(args.dqn_checkpoint),
        "meta_policy": checkpoint_identity(args.meta_checkpoint),
    }
    termination_model.training_config = {
        key: value for key, value in vars(args).items()
        if key not in {"checkpoint_out", "device"}
    }

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        termination_model.optimizer, T_max=args.episodes, eta_min=args.lr * 0.1
    )

    Path(args.checkpoint_out).parent.mkdir(parents=True, exist_ok=True)
    best_success = -1.0
    best_steps = 9999.0

    print(
        f"[3/3] Training Learned Termination "
        f"(zeta={args.deliberation_cost:g} actions, advantage={args.advantage}) "
        f"for {args.episodes} episodes..."
    )
    print("=" * 80)

    buffer_mismatch: deque = deque(maxlen=2000)
    buffer_normal: deque = deque(maxlen=2000)
    batch_size = 32

    for episode in range(1, args.episodes + 1):
        primitive_agent.set_tie_breaking(
            args.tie_margin, seed=args.seed + episode
        )
        goal_change_config = {
            "change_step_mode": "anchored",
            "anchor_fraction": float(rng.uniform(0.35, 0.65)),
            "severity": (
                "conflicting"
                if rng.random() < args.conflicting_ratio
                else rng.choice(["compatible", "decoy"])
            ),
            "decoy_duration": 10,
        }
        env = MultiItemEnv(
            grid_size=args.grid_size,
            layout=args.layout,
            num_keys=num_keys,
            key_placement=args.key_placement,
            order_length=args.order_length,
            max_steps=args.max_steps,
            goal_change_config=goal_change_config,
            seed=args.seed + episode,
        )
        obs, info = env.reset(seed=args.seed + episode)
        state = env.get_grid_state()
        ep_steps = 0
        done = False

        features_history = []
        actions_history = []
        advantages_history = []

        while not done and ep_steps < args.max_steps:
            opt_idx = meta_policy.select_option_index(state, eval_mode=True)
            chosen_color = goal_colors[opt_idx]
            active_option = options_dict[chosen_color]
            active_option.reset()

            while not done and ep_steps < args.max_steps:
                # 1. Step low-level option
                action = active_option.policy(state)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_steps += 1
                state = env.get_grid_state()
                done = terminated or truncated

                # 2. Natural completion check (reached sub-goal)
                if active_option.termination(state) >= 1.0 or done:
                    break

                # 3. Post-transition learned termination decision
                announced = state.get("unfulfilled_order", [])
                true_unfulfilled = state.get(
                    "true_unfulfilled_order", announced
                )
                current_external_goal = (
                    announced[0] if announced else chosen_color
                )
                mismatch = 1.0 if chosen_color not in announced else 0.0

                feat = termination_model.extract_features(
                    state, active_option, current_external_goal, mismatch
                )
                feat_t = torch.tensor(feat, dtype=torch.float32, device=args.device).unsqueeze(0)

                with torch.no_grad():
                    prob = termination_model.network.probability(feat_t).item()

                # Switching advantage in primitive actions.
                adv_switch = switching_advantage(
                    advantage_type=args.advantage,
                    state=state,
                    chosen_color=chosen_color,
                    unfulfilled=true_unfulfilled,
                    deliberation_cost=args.deliberation_cost,
                    meta_policy=meta_policy,
                    goal_colors=goal_colors,
                    device=args.device,
                )

                # Direct advantage target (1 if terminating is advantageous, else 0)
                target_action = 1 if adv_switch > 0 else 0
                adv_weight = min(abs(adv_switch), MAX_ADVANTAGE_ACTIONS)

                if mismatch > 0.5:
                    buffer_mismatch.append((feat, target_action, adv_weight))
                else:
                    buffer_normal.append((feat, target_action, adv_weight))

                features_history.append(feat)
                actions_history.append(target_action)
                advantages_history.append(adv_weight)

                # Execution decision: terminate if prob exceeds threshold
                should_term = (
                    rng.random() < 0.05
                    if rng.random() < 0.05
                    else (prob > termination_model.threshold)
                )
                if should_term:
                    break

        # Balanced batch update from replay pools
        if len(buffer_mismatch) >= 4 and len(buffer_normal) >= 16:
            for _ in range(4):
                n_m = min(16, len(buffer_mismatch))
                n_nm = min(32, len(buffer_normal))
                sample_m = rng.sample(buffer_mismatch, n_m)
                sample_nm = rng.sample(buffer_normal, n_nm)
                batch = sample_m + sample_nm
                rng.shuffle(batch)
                b_feats = [item[0] for item in batch]
                b_actions = [item[1] for item in batch]
                b_advs = [item[2] for item in batch]
                termination_model.train_step(
                    b_feats,
                    b_actions,
                    b_advs,
                    balance_mismatch=args.balanced_loss,
                )
        elif features_history:
            termination_model.train_step(
                features_history,
                actions_history,
                advantages_history,
                balance_mismatch=args.balanced_loss,
            )
        scheduler.step()

        # Periodic Evaluation
        if episode % args.eval_interval == 0 or episode == args.episodes:
            eval_succ, eval_steps, eval_switches = evaluate_learned_termination(
                termination_model=termination_model,
                meta_policy=meta_policy,
                options_dict=options_dict,
                grid_size=args.grid_size,
                layout=args.layout,
                num_keys=num_keys,
                key_placement=args.key_placement,
                order_length=args.order_length,
                max_steps=args.max_steps,
                num_eval_episodes=40,
            )

            is_best = (eval_succ > best_success) or (eval_succ == best_success and eval_steps < best_steps)
            if is_best:
                best_success = eval_succ
                best_steps = eval_steps
                termination_model.save(args.checkpoint_out)
                best_path = Path(args.checkpoint_out).with_name(f"{Path(args.checkpoint_out).stem}.best{Path(args.checkpoint_out).suffix}")
                termination_model.save(str(best_path))
                saved_str = f"| SAVED BEST ({eval_succ:.1%}, {eval_steps:.1f} steps)"
            else:
                saved_str = ""

            print(
                f"Episode {episode:4d}/{args.episodes} | eval success {eval_succ:.1%} | "
                f"avg steps {eval_steps:.1f} | switches {eval_switches:.1f} {saved_str}"
            )

    # Save last checkpoint
    last_path = Path(args.checkpoint_out).with_name(f"{Path(args.checkpoint_out).stem}.last{Path(args.checkpoint_out).suffix}")
    termination_model.save(str(last_path))

    print("=" * 80)
    print("Training Complete!")
    print(f"  Best Learned Termination model saved to: {args.checkpoint_out}")
    print(f"  Validation: {best_success:.1%} success, {best_steps:.1f} avg steps")
    print(f"  Last Learned Termination model saved to: {last_path}")


if __name__ == "__main__":
    main()
