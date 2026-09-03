#!/usr/bin/env python3
"""
Train the Learned Option Termination Controller β_θ(s, o, order) under deliberation costs.

Usage:
    python scripts/train_learned_termination.py \
      --dqn_checkpoint checkpoints/primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt \
      --meta_checkpoint checkpoints/meta_policy_dqn.pt \
      --deliberation_cost 2.0 \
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

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
from hrl_termination.envs.multi_item_env import MultiItemEnv
from hrl_termination.options.meta_policy import SMDPMetaPolicyDQN, extract_smdp_features
from hrl_termination.options.rl_navigate_to import RLNavigateToOption
from hrl_termination.termination.learned import LearnedTermination


def evaluate_learned_termination(
    termination_model: LearnedTermination,
    meta_policy: SMDPMetaPolicyDQN,
    options_dict: dict,
    grid_size: int,
    layout: str,
    num_keys: int,
    order_length: int,
    max_steps: int,
    deliberation_cost: float,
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
            "fixed_change_step": 30,
            "severity": "conflicting" if ep % 2 == 0 else "decoy",
            "decoy_duration": 10,
        }
        env = MultiItemEnv(
            grid_size=grid_size,
            layout=layout,
            num_keys=num_keys,
            order_length=order_length,
            max_steps=max_steps,
            goal_change_config=goal_change_config,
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

        if len(state.get("unfulfilled_order", [])) == 0:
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
    parser.add_argument("--meta_checkpoint", default=None)
    parser.add_argument("--deliberation_cost", type=float, default=2.0)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--layout", choices=["open", "four_rooms"], default="four_rooms")
    parser.add_argument("--num_keys", type=int, default=4)
    parser.add_argument("--order_length", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint_out", default="checkpoints/learned_termination.pt")
    args = parser.parse_args()

    # 1. Load low-level navigation DQN
    print(f"[1/3] Loading low-level primitive DQN from {args.dqn_checkpoint}...")
    primitive_agent = GoalConditionedDQN.load(args.dqn_checkpoint, device=args.device)
    primitive_agent.eval_mode = True

    goal_colors = ["red", "blue", "green", "yellow"][:args.num_keys]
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
    if args.meta_checkpoint and Path(args.meta_checkpoint).exists():
        print(f"[2/3] Loading Master Meta-Policy from {args.meta_checkpoint}...")
        meta_policy.load(args.meta_checkpoint)
    else:
        print("[2/3] Using initialized Meta-Policy...")

    # 3. Initialize Learned Termination model
    termination_model = LearnedTermination(
        goal_colors=goal_colors,
        grid_size=args.grid_size,
        deliberation_cost=args.deliberation_cost,
        lr=args.lr,
        device=args.device,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        termination_model.optimizer, T_max=args.episodes, eta_min=args.lr * 0.1
    )

    Path(args.checkpoint_out).parent.mkdir(parents=True, exist_ok=True)
    best_success = -1.0
    best_steps = 9999.0

    print(f"[3/3] Training Learned Termination (zeta={args.deliberation_cost:g}) for {args.episodes} episodes...")
    print("=" * 80)

    buffer_mismatch = deque(maxlen=2000)
    buffer_nomismatch = deque(maxlen=2000)

    for episode in range(1, args.episodes + 1):
        goal_change_config = {
            "fixed_change_step": random.randint(25, 45),
            "severity": random.choice(["conflicting", "compatible", "decoy"]),
            "decoy_duration": 10,
        }
        env = MultiItemEnv(
            grid_size=args.grid_size,
            layout=args.layout,
            num_keys=args.num_keys,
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
                unfulfilled = state.get("unfulfilled_order", [])
                current_external_goal = unfulfilled[0] if unfulfilled else chosen_color
                mismatch = 1.0 if chosen_color not in unfulfilled else 0.0

                feat = termination_model.extract_features(
                    state, active_option, current_external_goal, mismatch
                )
                feat_t = torch.tensor(feat, dtype=torch.float32, device=args.device).unsqueeze(0)

                with torch.no_grad():
                    prob = termination_model.network.probability(feat_t).item()

                # Exploration: explore termination on mismatch; maintain option persistence otherwise
                eps = max(0.05, 0.4 * (1.0 - (episode / (args.episodes * 0.7))))
                if random.random() < eps:
                    if mismatch == 1.0:
                        term_action = 1 if random.random() < 0.7 else 0
                    else:
                        term_action = 1 if random.random() < 0.02 else 0
                else:
                    term_action = 1 if random.random() < prob else 0

                # Compute Option-Critic SMDP advantage: A_switch = V(s) - zeta - Q(s, o)
                mask = meta_policy.get_valid_mask(state)
                feat_meta = extract_smdp_features(state, meta_policy.goal_colors, meta_policy.grid_size)
                with torch.no_grad():
                    feat_m_t = torch.tensor(feat_meta, dtype=torch.float32, device=args.device).unsqueeze(0)
                    q_vals = meta_policy.q_net(feat_m_t).squeeze(0)
                    valid_q = q_vals[mask]
                    v_s = valid_q.max().item() if len(valid_q) > 0 else 0.0
                    if chosen_color in unfulfilled:
                        q_cur = q_vals[goal_colors.index(chosen_color)].item()
                    else:
                        q_cur = -1.0
                adv_switch = v_s - args.deliberation_cost - q_cur
                adv = adv_switch if term_action == 1 else -adv_switch

                features_history.append(feat)
                actions_history.append(term_action)
                advantages_history.append(adv)

                if mismatch == 1.0:
                    buffer_mismatch.append((feat, term_action, adv))
                else:
                    buffer_nomismatch.append((feat, term_action, adv))

                if term_action == 1:
                    break

        # Policy-gradient update using balanced replay buffer or episode trajectory
        if len(buffer_mismatch) >= 5 and len(buffer_nomismatch) >= 5:
            batch_m = random.sample(buffer_mismatch, min(24, len(buffer_mismatch)))
            batch_nm = random.sample(buffer_nomismatch, min(24, len(buffer_nomismatch)))
            batch = batch_m + batch_nm
            b_feat = [b[0] for b in batch]
            b_act = [b[1] for b in batch]
            b_adv = [b[2] for b in batch]
            termination_model.train_step(b_feat, b_act, b_adv)
        elif features_history:
            termination_model.train_step(features_history, actions_history, advantages_history)
        scheduler.step()

        # Periodic Evaluation
        if episode % args.eval_interval == 0 or episode == args.episodes:
            eval_succ, eval_steps, eval_switches = evaluate_learned_termination(
                termination_model=termination_model,
                meta_policy=meta_policy,
                options_dict=options_dict,
                grid_size=args.grid_size,
                layout=args.layout,
                num_keys=args.num_keys,
                order_length=args.order_length,
                max_steps=args.max_steps,
                deliberation_cost=args.deliberation_cost,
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
