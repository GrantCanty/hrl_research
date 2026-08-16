#!/usr/bin/env python3
"""Greedily evaluate static primitive-DQN checkpoints on held-out episodes.

This evaluates the low-level navigation skill only: each episode has one fixed
target colour and the DQN acts with epsilon=0.  It is intentionally separate
from ``compare_agents.py``, which evaluates flat RL and option-termination
systems under dynamic goal changes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv


ADJACENT_ROOM_PAIRS = {
    frozenset(("top_left", "top_right")),
    frozenset(("top_left", "bottom_left")),
    frozenset(("top_right", "bottom_right")),
    frozenset(("bottom_left", "bottom_right")),
}


def target_relation(state: dict, target: str) -> str:
    """Classify the target room relative to the initial agent room."""
    agent_room = state["agent_room"]
    target_room = state["goal_rooms"][target]
    if agent_room is None:
        return "doorway_start"
    if agent_room == target_room:
        return "same_room"
    if frozenset((agent_room, target_room)) in ADJACENT_ROOM_PAIRS:
        return "adjacent_room"
    return "diagonal_room"


def evaluate_checkpoint(
    checkpoint_path: str, *, episodes: int, seed: int, grid_size: int,
    num_keys: int, layout: str, max_steps: int, device: str,
    progress_interval: int, epsilon: float,
) -> dict[str, Any]:
    """Run one checkpoint greedily on a reproducible static held-out set."""
    agent = GoalConditionedDQN.load(checkpoint_path, device=device)
    if agent.grid_size != grid_size or len(agent.goal_names) != num_keys:
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not match grid_size={grid_size} "
            f"and num_keys={num_keys}."
        )

    groups: dict[str, dict[str, float | int]] = {}
    total_successes = 0
    total_steps = 0
    total_success_steps = 0
    env = DynamicGoalEnv(
        grid_size=grid_size,
        num_keys=num_keys,
        layout=layout,
        max_steps=max_steps,
        goal_change_config={"fixed_change_step": max_steps + 1},
        seed=seed,
    )
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            env.reset(seed=episode_seed)
            target = env.goal_colors[episode % len(env.goal_colors)]
            env.current_goal = target
            env.mission = f"pick up the {target} key"
            state = env.get_grid_state()
            relation = target_relation(state, target)
            group = groups.setdefault(
                relation,
                {"episodes": 0, "successes": 0, "steps": 0, "success_steps": 0},
            )

            success = False
            steps = 0
            for steps in range(1, max_steps + 1):
                action = agent.act(state, target, epsilon=epsilon)
                _, reward, terminated, truncated, _ = env.step(action)
                state = env.get_grid_state()
                if terminated or truncated:
                    success = terminated and reward > 0
                    break

            group["episodes"] += 1
            group["successes"] += int(success)
            group["steps"] += steps
            group["success_steps"] += steps if success else 0
            total_successes += int(success)
            total_steps += steps
            total_success_steps += steps if success else 0
            if progress_interval and (episode + 1) % progress_interval == 0:
                print(
                    f"[{Path(checkpoint_path).stem}] evaluated {episode + 1}/{episodes} | "
                    f"success so far {total_successes / (episode + 1):.1%}",
                    flush=True,
                )
    finally:
        env.close()

    by_relation = {
        relation: {
            "episodes": int(group["episodes"]),
            "successes": int(group["successes"]),
            "success_rate": group["successes"] / group["episodes"],
            "mean_steps": group["steps"] / group["episodes"],
            "mean_steps_on_success": (
                group["success_steps"] / group["successes"]
                if group["successes"] else None
            ),
        }
        for relation, group in sorted(groups.items())
    }
    return {
        "checkpoint": checkpoint_path,
        "feature_strategy": agent.feature_strategy,
        "episodes": episodes,
        "successes": total_successes,
        "success_rate": total_successes / episodes if episodes else 0.0,
        "mean_steps": total_steps / episodes if episodes else 0.0,
        "mean_steps_on_success": (
            total_success_steps / total_successes if total_successes else None
        ),
        "by_target_relation": by_relation,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate static primitive DQNs greedily on held-out episode seeds."
    )
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument(
        "--seed", type=int, default=100_000,
        help="First held-out episode seed; default avoids the 42+ training sequence.",
    )
    parser.add_argument("--grid_size", type=int, default=13)
    parser.add_argument("--num_keys", type=int, default=4)
    parser.add_argument("--layout", choices=("open", "four_rooms"), default="four_rooms")
    parser.add_argument("--max_steps", type=int, default=150)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--epsilon", type=float, default=0.0,
        help="Exploration rate for an audit run; use 0 for the required greedy evaluation.",
    )
    parser.add_argument(
        "--progress_interval", type=int, default=100,
        help="Print progress after this many episodes per checkpoint; 0 disables it.",
    )
    parser.add_argument("--output", default="results/primitive_dqn_evaluation.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for checkpoint in args.checkpoints:
        result = evaluate_checkpoint(
            checkpoint,
            episodes=args.episodes,
            seed=args.seed,
            grid_size=args.grid_size,
            num_keys=args.num_keys,
            layout=args.layout,
            max_steps=args.max_steps,
            device=args.device,
            progress_interval=args.progress_interval,
            epsilon=args.epsilon,
        )
        results.append(result)
        print(
            f"{Path(checkpoint).stem}: success={result['success_rate']:.1%}, "
            f"mean steps={result['mean_steps']:.1f}, "
            f"successful steps={result['mean_steps_on_success']}"
        )
        for relation, metrics in result["by_target_relation"].items():
            print(
                f"  {relation}: success={metrics['success_rate']:.1%} "
                f"({metrics['successes']}/{metrics['episodes']}), "
                f"mean steps={metrics['mean_steps']:.1f}, "
                f"successful steps={metrics['mean_steps_on_success']}"
            )

    payload = {
        "protocol": {
            "epsilon": args.epsilon,
            "static_target": True,
            "episodes": args.episodes,
            "first_seed": args.seed,
            "grid_size": args.grid_size,
            "layout": args.layout,
            "max_steps": args.max_steps,
        },
        "results": results,
    }
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Saved held-out primitive evaluation to {output_path}")


if __name__ == "__main__":
    main()
