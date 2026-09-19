#!/usr/bin/env python3
"""
Train the SMDP Master Meta-Policy over options for multi-item order fulfillment.

Usage:
    python scripts/train_meta_policy.py \
      --dqn_checkpoint checkpoints/primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt \
      --episodes 3000 \
      --checkpoint_out checkpoints/meta_policy_dqn.pt
"""

import argparse
import random
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.agents.goal_conditioned_dqn import (
    GoalConditionedDQN,
    checkpoint_goal_colors,
)
from hrl_termination.envs.dynamic_goal_env import KEY_PLACEMENTS
from hrl_termination.envs.multi_item_env import MultiItemEnv
from hrl_termination.options.meta_policy import SMDPMetaPolicyDQN
from hrl_termination.options.rl_navigate_to import RLNavigateToOption


def evaluate_meta_policy(
    meta_policy: SMDPMetaPolicyDQN,
    options_dict: dict,
    grid_size: int,
    layout: str,
    num_keys: int,
    key_placement: str,
    order_length: int,
    max_steps: int,
    num_eval_episodes: int = 200,
    base_seed: int = 200_000,
) -> tuple[float, float, float]:
    """Evaluate meta-policy greedily across fixed evaluation seeds."""
    successes = 0
    total_steps_list = []
    items_collected_list = []

    for ep in range(num_eval_episodes):
        seed = base_seed + ep
        env = MultiItemEnv(
            grid_size=grid_size,
            layout=layout,
            num_keys=num_keys,
            key_placement=key_placement,
            order_length=order_length,
            max_steps=max_steps,
            seed=seed,
        )
        obs, info = env.reset(seed=seed)
        state = env.get_grid_state()
        ep_steps = 0
        done = False

        while not done and ep_steps < max_steps:
            opt_idx = meta_policy.select_option_index(state, eval_mode=True)
            chosen_color = meta_policy.goal_colors[opt_idx]
            active_option = options_dict[chosen_color]
            active_option.reset()

            # Execute option until natural termination or timeout
            while not done and ep_steps < max_steps:
                action = active_option.policy(state)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_steps += 1
                state = env.get_grid_state()
                done = terminated or truncated
                if active_option.termination(state) >= 1.0:
                    break

        if len(state.get("true_unfulfilled_order", state.get("unfulfilled_order", []))) == 0:
            successes += 1
        total_steps_list.append(ep_steps)
        items_collected_list.append(len(state.get("collected_items", [])))

    success_rate = successes / num_eval_episodes
    mean_steps = float(np.mean(total_steps_list))
    mean_items = float(np.mean(items_collected_list))
    return success_rate, mean_steps, mean_items


def _last_checkpoint_path(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    return path.with_name(f"{path.stem}.last{path.suffix}")


def _best_checkpoint_path(checkpoint_path: str | Path) -> Path:
    path = Path(checkpoint_path)
    if path.stem.endswith(".best"):
        return path
    return path.with_name(f"{path.stem}.best{path.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train high-level SMDP Meta-Policy.")
    parser.add_argument("--dqn_checkpoint", required=True, help="Path to low-level primitive DQN.")
    parser.add_argument("--episodes", type=int, default=3000)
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
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument(
        "--updates_per_macro", type=int, default=4,
        help="Number of replay updates after each completed option (default: 4).",
    )
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint_out", default="checkpoints/meta_policy_dqn.pt")
    parser.add_argument("--min_epsilon", type=float, default=0.05)
    parser.add_argument("--max_epsilon", type=float, default=1.0)
    args = parser.parse_args()
    if args.updates_per_macro < 1:
        parser.error("--updates_per_macro must be at least 1")
    if not 0.0 <= args.min_epsilon <= 1.0:
        parser.error("--min_epsilon must be between 0.0 and 1.0")
    if not 0.0 <= args.max_epsilon <= 1.0:
        parser.error("--max_epsilon must be between 0.0 and 1.0")
    if args.min_epsilon > args.max_epsilon:
        parser.error("--min_epsilon must be less than --max_epsilon")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("WARNING: CUDA was requested but torch.cuda.is_available() is False. Falling back to CPU.", file=sys.stderr)
        args.device = "cpu"
    elif args.device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        print("WARNING: MPS was requested but is not available. Falling back to CPU.", file=sys.stderr)
        args.device = "cpu"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load low-level navigation DQN
    print(f"[1/3] Loading low-level primitive DQN from {args.dqn_checkpoint}...")
    primitive_agent = GoalConditionedDQN.load(args.dqn_checkpoint, device=args.device)
    primitive_agent.eval_mode = True

    # Build options dictionary
    goal_colors = checkpoint_goal_colors(primitive_agent, args.num_keys)
    num_keys = len(goal_colors)
    options_dict = {
        color: RLNavigateToOption(color, primitive_agent)
        for color in goal_colors
    }

    # Initialize high-level SMDP Meta-Policy
    print(f"[2/3] Initializing SMDP Meta-Policy (options={goal_colors})...")
    meta_policy = SMDPMetaPolicyDQN(
        goal_colors=goal_colors,
        grid_size=args.grid_size,
        hidden_dim=args.hidden_dim,
        learning_rate=args.lr,
        gamma=args.gamma,
        epsilon=args.max_epsilon,
        seed=args.seed,
        device=args.device,
    )

    Path(args.checkpoint_out).parent.mkdir(parents=True, exist_ok=True)
    best_success = -1.0
    best_steps = 9999.0

    print(f"[3/3] Starting SMDP training for {args.episodes} episodes...")
    print("=" * 80)

    for episode in range(1, args.episodes + 1):
        # Epsilon decay: 1.0 -> 0.05 over 60% of training
        decay_episodes = int(args.episodes * 0.6)
        meta_policy.epsilon = max(args.min_epsilon, args.max_epsilon - (episode / max(1, decay_episodes)) * (args.max_epsilon- args.min_epsilon))

        env = MultiItemEnv(
            grid_size=args.grid_size,
            layout=args.layout,
            num_keys=num_keys,
            key_placement=args.key_placement,
            order_length=args.order_length,
            max_steps=args.max_steps,
            seed=args.seed + episode,
        )
        obs, info = env.reset(seed=args.seed + episode)
        state = env.get_grid_state()
        ep_steps = 0
        done = False
        losses = []

        while not done and ep_steps < args.max_steps:
            # 1. High-level choice: select option
            opt_idx = meta_policy.select_option_index(state, eval_mode=False)
            chosen_color = goal_colors[opt_idx]
            active_option = options_dict[chosen_color]
            active_option.reset()

            macro_reward = 0.0
            macro_steps = 0
            start_state = dict(state)

            # 2. Low-level execution: run option until completion or timeout
            while not done and ep_steps < args.max_steps:
                action = active_option.policy(state)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_steps += 1
                macro_steps += 1
                state = env.get_grid_state()
                done = terminated or truncated

                # Discounted macro-step reward accumulation
                macro_reward += (args.gamma ** (macro_steps - 1)) * reward

                if active_option.termination(state) >= 1.0:
                    break

            # 3. Store SMDP macro-step transition
            meta_policy.store_transition(
                state=start_state,
                option_idx=opt_idx,
                smdp_reward=macro_reward,
                next_state=state,
                done=done,
                steps=macro_steps,
            )

            # 4. Perform SMDP Bellman update
            # One environment episode contains only a handful of macro
            # transitions.  Several replay updates per macro-step make each
            # of those sparse terminal rewards useful without changing the
            # data distribution.
            for _ in range(args.updates_per_macro):
                loss = meta_policy.update(batch_size=64)
                if loss is not None:
                    losses.append(loss)

        # Periodic Evaluation
        if episode % args.eval_interval == 0 or episode == args.episodes:
            mean_loss = float(np.mean(losses)) if losses else 0.0
            eval_succ, eval_steps, eval_items = evaluate_meta_policy(
                meta_policy=meta_policy,
                options_dict=options_dict,
                grid_size=args.grid_size,
                layout=args.layout,
                num_keys=num_keys,
                key_placement=args.key_placement,
                order_length=args.order_length,
                max_steps=args.max_steps,
                num_eval_episodes=200,
            )

            is_best = (eval_succ > best_success) or (eval_succ == best_success and eval_steps < best_steps)
            if is_best:
                best_success = eval_succ
                best_steps = eval_steps
                meta_policy.save(args.checkpoint_out)
                meta_policy.save(str(_best_checkpoint_path(args.checkpoint_out)))
                saved_str = f"| SAVED BEST ({eval_succ:.1%}, {eval_steps:.1f} steps)"
            else:
                saved_str = ""

            print(
                f"Episode {episode:4d}/{args.episodes} | eps {meta_policy.epsilon:.2f} | "
                f"loss {mean_loss:.4f} | eval success {eval_succ:.1%} | "
                f"avg steps {eval_steps:.1f} | items {eval_items:.2f}/3 {saved_str}"
            )

    # Export final (last) training checkpoint
    last_checkpoint_path = _last_checkpoint_path(args.checkpoint_out)
    meta_policy.save(str(last_checkpoint_path))

    print("=" * 80)
    print("Training Complete!")
    print(f"  Best Meta-Policy saved to: {args.checkpoint_out} (and {_best_checkpoint_path(args.checkpoint_out)})")
    print(f"  Validation: {best_success:.1%} success, {best_steps:.1f} avg steps")
    print(f"  Last Meta-Policy saved to: {last_checkpoint_path}")


if __name__ == "__main__":
    main()
