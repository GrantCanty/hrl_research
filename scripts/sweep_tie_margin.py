#!/usr/bin/env python3
"""
Sweep the DQN tie-breaking margin and tabulate its effect.

For each margin the trained primitive DQN is run greedily, with random
tie-breaking among legal actions whose Q-value lies within the margin of the
best, on two tasks with paired seeds:

* flat RL on the multi-item order task (13x13 four rooms, 3 items, 250 steps),
  where the deterministic argmax policy falls into period-2 cycles at doorways;
* single-goal navigation (13x13 four rooms, 150 steps), the DQN's own training
  task, as a control that the margin does not degrade normal behaviour.

It also reports, for the visited multi-item states, how often a second legal
action lies within each margin of the best: once that fraction is large the
margin is overriding real preferences rather than breaking ties.

Writes ``tie_margin_sweep.csv``, ``tie_margin_sweep.md`` and
``tie_margin_sweep.json`` to ``--output_dir``.

Usage:
    python scripts/sweep_tie_margin.py \
      --dqn_checkpoint checkpoints/primitive_dqns/primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt \
      --num_episodes 200 --output_dir results/tie_margin_sweep
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.agents.goal_conditioned_dqn import (  # noqa: E402
    GoalConditionedDQN,
    checkpoint_goal_colors,
    valid_action_mask,
)
from hrl_termination.envs.dynamic_goal_env import (  # noqa: E402
    KEY_PLACEMENTS,
    DynamicGoalEnv,
)
from hrl_termination.envs.multi_item_env import MultiItemEnv  # noqa: E402


def run_flat_multi(agent: GoalConditionedDQN, seed: int, args) -> Tuple[bool, int]:
    """Flat RL toward the first outstanding item; no order changes."""
    env = MultiItemEnv(
        grid_size=args.grid_size, layout=args.layout, num_keys=args.num_keys,
        key_placement=args.key_placement,
        order_length=args.order_length, max_steps=args.multi_max_steps, seed=seed,
    )
    env.reset()
    state = env.get_grid_state()
    prev = None
    steps = 0
    while steps < args.multi_max_steps:
        outstanding = state["unfulfilled_order"]
        if not outstanding:
            break
        state["prev_action"] = prev
        action = agent.act(state, outstanding[0])
        env.step(action)
        prev = action
        steps += 1
        state = env.get_grid_state()
    return len(state.get("true_unfulfilled_order", state["unfulfilled_order"])) == 0, steps


def run_single(agent: GoalConditionedDQN, seed: int, args) -> Tuple[bool, int]:
    """Single-goal navigation on the DQN's training task."""
    env = DynamicGoalEnv(
        grid_size=args.grid_size, layout=args.layout, num_keys=args.num_keys,
        key_placement=args.key_placement, max_steps=args.single_max_steps, seed=seed,
    )
    _, info = env.reset(seed=seed)
    goal = info["current_goal"]
    state = env.get_grid_state()
    prev = None
    steps = 0
    done = False
    reward = 0.0
    terminated = False
    while not done:
        state["prev_action"] = prev
        action = agent.act(state, goal)
        _, reward, terminated, truncated, _ = env.step(action)
        prev = action
        steps += 1
        done = terminated or truncated
        state = env.get_grid_state()
    return bool(terminated and reward > 0), steps


def tie_frequency(agent: GoalConditionedDQN, margins: List[float], args) -> Dict[float, float]:
    """Fraction of visited multi-item states with a second action within each margin."""
    agent.set_tie_breaking(0.0)
    counts = {m: 0 for m in margins if m > 0}
    total = 0
    for i in range(args.tie_freq_episodes):
        env = MultiItemEnv(
            grid_size=args.grid_size, layout=args.layout, num_keys=args.num_keys,
            key_placement=args.key_placement,
            order_length=args.order_length, max_steps=args.multi_max_steps,
            seed=args.seed + 50_000 + i,
        )
        env.reset()
        state = env.get_grid_state()
        prev = None
        for _ in range(args.multi_max_steps):
            outstanding = state["unfulfilled_order"]
            if not outstanding:
                break
            state["prev_action"] = prev
            q = agent.action_values(state, outstanding[0])
            q = np.where(valid_action_mask(state), q, -1e9)
            best = q.max()
            for m in counts:
                counts[m] += int(np.sum(q >= best - m) > 1)
            total += 1
            action = agent.act(state, outstanding[0])
            env.step(action)
            prev = action
            state = env.get_grid_state()
    return {m: (c / total if total else 0.0) for m, c in counts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep the DQN tie-breaking margin.")
    parser.add_argument("--dqn_checkpoint", required=True)
    parser.add_argument("--margins", type=float, nargs="+",
                        default=[0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
    parser.add_argument("--num_episodes", type=int, default=200)
    parser.add_argument("--tie_freq_episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--layout", default="four_rooms")
    parser.add_argument(
        "--num_keys", type=int, default=None,
        help="Defaults to the DQN checkpoint's own palette size; passing a "
             "value that disagrees with it is an error.",
    )
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help="'uniform' scatters the keys over free interior cells; 'rooms' "
             "reproduces the old one-key-per-room layout (max 4 keys).",
    )
    parser.add_argument("--order_length", type=int, default=3)
    parser.add_argument("--multi_max_steps", type=int, default=250)
    parser.add_argument("--single_max_steps", type=int, default=150)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output_dir", default="results/tie_margin_sweep")
    args = parser.parse_args()

    agent = GoalConditionedDQN.load(args.dqn_checkpoint, device=args.device)
    agent.eval_mode = True
    args.num_keys = len(checkpoint_goal_colors(agent, args.num_keys))

    rows = []
    for margin in args.margins:
        agent.set_tie_breaking(margin, seed=args.seed)
        multi = [run_flat_multi(agent, args.seed + i, args) for i in range(args.num_episodes)]
        agent.set_tie_breaking(margin, seed=args.seed)
        single = [run_single(agent, args.seed + 10_000 + i, args) for i in range(args.num_episodes)]
        rows.append({
            "margin": margin,
            "multi_success": float(np.mean([s for s, _ in multi])),
            "multi_timeout": float(np.mean([t >= args.multi_max_steps for _, t in multi])),
            "multi_mean_steps": float(np.mean([t for _, t in multi])),
            "single_success": float(np.mean([s for s, _ in single])),
            "single_timeout": float(np.mean([t >= args.single_max_steps for _, t in single])),
            "single_mean_steps": float(np.mean([t for _, t in single])),
        })
        print(f"margin {margin:.2f} done")

    freq = tie_frequency(agent, args.margins, args)
    for row in rows:
        row["tie_fraction"] = freq.get(row["margin"], 0.0)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fields = ["margin", "multi_success", "multi_timeout", "multi_mean_steps",
              "single_success", "single_timeout", "single_mean_steps", "tie_fraction"]
    with open(out / "tie_margin_sweep.csv", "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    header = (
        "| Margin | Multi-item success | Multi-item timeouts | Multi-item mean steps | "
        "Single-goal success | Single-goal timeouts | Single-goal mean steps | "
        "States with a tie |\n|---|---|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {r['margin']:.2f} | {r['multi_success']:.1%} | {r['multi_timeout']:.1%} | "
        f"{r['multi_mean_steps']:.1f} | {r['single_success']:.1%} | {r['single_timeout']:.1%} | "
        f"{r['single_mean_steps']:.1f} | {r['tie_fraction']:.1%} |\n"
        for r in rows
    )
    md = (
        "# DQN tie-breaking margin sweep\n\n"
        f"Checkpoint: `{args.dqn_checkpoint}`\n\n"
        f"{args.num_episodes} paired episodes per setting. Multi-item: flat RL toward the first "
        f"outstanding item, {args.grid_size}x{args.grid_size} {args.layout}, {args.order_length} items, "
        f"{args.multi_max_steps}-step limit, no order changes. Single-goal: {args.single_max_steps}-step "
        f"limit. \"States with a tie\" is the fraction of visited multi-item states in which a second "
        f"legal action lies within the margin of the best Q-value ({args.tie_freq_episodes} episodes).\n\n"
        + header + body
    )
    (out / "tie_margin_sweep.md").write_text(md)
    with open(out / "tie_margin_sweep.json", "w") as fp:
        json.dump({"args": vars(args), "rows": rows}, fp, indent=2)

    print()
    print(md)
    print(f"Wrote tie_margin_sweep.{{csv,md,json}} to {out}")


if __name__ == "__main__":
    main()
