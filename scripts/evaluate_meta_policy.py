#!/usr/bin/env python3
"""Evaluate a trained multi-item meta-policy on held-out environment seeds."""

from __future__ import annotations

import argparse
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
from hrl_termination.options.navigate_to import NavigateToOption
from hrl_termination.options.rl_navigate_to import RLNavigateToOption


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a multi-item meta-policy on held-out seeds."
    )
    parser.add_argument("--meta_checkpoint", required=True)
    parser.add_argument("--dqn_checkpoint", required=True)
    parser.add_argument("--num_episodes", type=int, default=500)
    parser.add_argument("--base_seed", type=int, default=300_000)
    parser.add_argument(
        "--progress_interval", type=int, default=100,
        help="Print running metrics every N episodes (default: 100).",
    )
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
    parser.add_argument(
        "--device", default="cpu",
        help="Torch device for learned policies, e.g. cpu, cuda, cuda:0, or mps.",
    )
    parser.add_argument(
        "--option_policy", choices=["rl", "bfs"], default="rl",
        help="Use learned navigation (the trained setting) or BFS for diagnosis.",
    )
    args = parser.parse_args()
    if args.num_episodes < 1:
        parser.error("--num_episodes must be positive")
    if args.progress_interval < 1:
        parser.error("--progress_interval must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available in this Python environment")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS was requested but is not available in this Python environment")

    # The primitive checkpoint fixes the palette; the meta-policy is then
    # checked against it when it loads.
    primitive_agent = GoalConditionedDQN.load(args.dqn_checkpoint, device=args.device)
    primitive_agent.eval_mode = True
    goal_colors = checkpoint_goal_colors(primitive_agent, args.num_keys)
    num_keys = len(goal_colors)

    meta_policy = SMDPMetaPolicyDQN(
        goal_colors=goal_colors, grid_size=args.grid_size, device=args.device
    )
    meta_policy.load(args.meta_checkpoint)
    meta_policy.q_net.eval()
    meta_policy.target_net.eval()

    if args.option_policy == "rl":
        options = {color: RLNavigateToOption(color, primitive_agent) for color in goal_colors}
    else:
        options = {color: NavigateToOption(color) for color in goal_colors}

    successes, steps, items, decisions = 0, [], [], []
    for episode in range(args.num_episodes):
        seed = args.base_seed + episode
        env = MultiItemEnv(
            grid_size=args.grid_size, layout=args.layout, num_keys=num_keys,
            key_placement=args.key_placement,
            order_length=args.order_length, max_steps=args.max_steps, seed=seed,
        )
        env.reset(seed=seed)
        state = env.get_grid_state()
        done = False
        episode_steps = 0
        episode_decisions = 0
        while not done and episode_steps < args.max_steps:
            option_index = meta_policy.select_option_index(state, eval_mode=True)
            active_option = options[goal_colors[option_index]]
            active_option.reset()
            episode_decisions += 1
            while not done and episode_steps < args.max_steps:
                _, _, terminated, truncated, _ = env.step(active_option.policy(state))
                episode_steps += 1
                state = env.get_grid_state()
                done = terminated or truncated
                if active_option.termination(state) >= 1.0:
                    break
        successes += int(not state.get("true_unfulfilled_order", state.get("unfulfilled_order", [])))
        steps.append(episode_steps)
        items.append(len(state.get("collected_items", [])))
        decisions.append(episode_decisions)
        completed = episode + 1
        if completed % args.progress_interval == 0 or completed == args.num_episodes:
            print(
                f"Progress: {completed}/{args.num_episodes} | "
                f"success {successes / completed:.1%} | "
                f"steps {np.mean(steps):.1f} ± {np.std(steps):.1f} | "
                f"items {np.mean(items):.2f}/{args.order_length} | "
                f"meta decisions {np.mean(decisions):.2f}"
            )

    print(f"Episodes: {args.num_episodes} (held-out seeds {args.base_seed}-{args.base_seed + args.num_episodes - 1})")
    print(f"Option policy: {args.option_policy}")
    print(f"Success: {successes / args.num_episodes:.1%} ({successes}/{args.num_episodes})")
    print(f"Steps: {np.mean(steps):.1f} ± {np.std(steps):.1f}")
    print(f"Items collected: {np.mean(items):.2f}/{args.order_length}")
    print(f"Meta decisions: {np.mean(decisions):.2f}")


if __name__ == "__main__":
    main()
