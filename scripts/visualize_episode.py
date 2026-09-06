#!/usr/bin/env python3
"""
Visualize a single episode with goal changes, mismatch scores,
and termination events.

Usage:
    python scripts/visualize_episode.py
    python scripts/visualize_episode.py --termination_strategy immediate --render
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from hrl_termination.envs.dynamic_goal_env import (
    GOAL_COLORS,
    KEY_PLACEMENTS,
    DynamicGoalEnv,
)
from hrl_termination.envs.goal_change_generator import (
    TriggerMode, ChangeSeverity, ChangeFrequency,
)
from hrl_termination.experiments.configs import ExperimentConfig
from hrl_termination.experiments.runner import (
    create_mismatch_detector,
    create_termination_strategy,
)
from hrl_termination.options.meta_policy import GreedyMetaPolicy
from hrl_termination.options.navigate_to import NavigateToOption


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize a single episode."
    )
    parser.add_argument("--grid_size", type=int, default=8)
    parser.add_argument("--num_keys", type=int, default=6)
    parser.add_argument(
        "--key_placement", choices=KEY_PLACEMENTS, default="uniform",
        help="'uniform' scatters the keys over free interior cells; 'rooms' "
             "reproduces the old one-key-per-room layout (max 4 keys).",
    )
    parser.add_argument("--layout", choices=["open", "four_rooms"], default="open")
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--goal_change_step", type=int, default=25)
    parser.add_argument("--change_severity", type=str, default="conflicting")
    parser.add_argument("--termination_strategy", type=str, default="value_based")
    parser.add_argument("--mismatch_type", type=str, default="value_based")
    parser.add_argument("--deliberation_cost", type=float, default=2.0)
    parser.add_argument("--mismatch_threshold", type=float, default=0.5)
    parser.add_argument("--learned_checkpoint", default=None,
                        help="Required when --termination_strategy learned.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_switches", type=int, default=1,
                        help="Number of goal switches per episode (1 for single, 2+ for multi-goal).")
    parser.add_argument("--ascii", "--asci", dest="ascii", action="store_true",
                        help="Print ASCII grid map at each step.")
    parser.add_argument("--render", action="store_true",
                        help="Render the environment GUI window (requires display).")
    parser.add_argument("--save_gif", action="store_true",
                        help="Save episode animation as a GIF file in results/episode.gif.")
    return parser.parse_args()


def render_ascii(env: DynamicGoalEnv) -> str:
    """Render the current environment state as a clean ASCII grid map."""
    grid_state = env.get_grid_state()
    walkable = grid_state["walkable"]
    w, h = grid_state["width"], grid_state["height"]
    agent_pos = grid_state["agent_pos"]
    agent_dir = grid_state["agent_dir"]
    key_positions = grid_state["key_positions"]

    dir_chars = {0: ">", 1: "v", 2: "<", 3: "^"}
    agent_char = dir_chars.get(agent_dir, "A")

    lines = []
    for y in range(h):
        row = []
        for x in range(w):
            pos = (x, y)
            if pos == agent_pos:
                row.append(agent_char)
            elif not walkable[x, y]:
                row.append("#")
            else:
                # Check for key
                key_found = False
                for color, kpos in key_positions.items():
                    if kpos == pos:
                        row.append(color[0].upper())
                        key_found = True
                        break
                if not key_found:
                    row.append(".")
        lines.append(" ".join(row))

    return "\n".join(lines)


def main():
    args = parse_args()

    config = ExperimentConfig(
        grid_size=args.grid_size,
        num_keys=args.num_keys,
        layout=args.layout,
        key_placement=args.key_placement,
        max_steps=args.max_steps,
        goal_change_mode="fixed_step",
        goal_change_step=args.goal_change_step,
        change_severity=args.change_severity,
        termination_strategy=args.termination_strategy,
        mismatch_type=args.mismatch_type,
        deliberation_cost=args.deliberation_cost,
        mismatch_threshold=args.mismatch_threshold,
        learned_checkpoint=args.learned_checkpoint,
        seed=args.seed,
    )

    goal_change_config = {
        "mode": TriggerMode.FIXED_STEP,
        "severity": ChangeSeverity(args.change_severity),
        "frequency": ChangeFrequency.SINGLE,
        "fixed_change_step": args.goal_change_step,
    }

    # Create environment
    render_mode = "rgb_array" if (args.save_gif or not args.render) else "human"
    env = DynamicGoalEnv(
        grid_size=args.grid_size,
        num_keys=args.num_keys,
        layout=args.layout,
        key_placement=args.key_placement,
        max_steps=args.max_steps,
        goal_change_config=goal_change_config,
        render_mode=render_mode,
        seed=args.seed,
    )

    # Components
    mismatch_detector = create_mismatch_detector(args.mismatch_type)
    termination_strategy = create_termination_strategy(
        args.termination_strategy, config
    )
    meta_policy = GreedyMetaPolicy()

    # Reset
    obs, info = env.reset(seed=args.seed)
    grid_state = env.get_grid_state()
    print(f"Initial goal: {info['current_goal']}")
    print(f"Key positions: {info['key_positions']}")
    print(f"Agent start: {grid_state['agent_pos']}")
    print("\nInitial Grid Map (# = wall, R/B/G/Y = key, ^/>/v/< = agent):")
    print(render_ascii(env))
    print()

    # Create options
    options = {
        color: NavigateToOption(target_color=color)
        for color in env.goal_colors
    }

    # Select initial option
    active_option = meta_policy.select_option(
        grid_state, info["current_goal"], options
    )
    print(f"Selected option: {active_option.name}")

    frames = []
    if args.save_gif:
        frames.append(env.render())

    # Episode loop
    done = False
    step = 0
    option_step_count = 0

    while not done:
        grid_state = env.get_grid_state()
        current_goal = env.current_goal

        # Mismatch
        mismatch = mismatch_detector.compute(grid_state, active_option, current_goal)

        # Termination logic
        natural_term = active_option.termination(grid_state) >= 1.0
        strategy_term = termination_strategy.should_terminate(
            state=grid_state,
            active_option=active_option,
            current_goal=current_goal,
            mismatch_signal=mismatch,
            step_count=option_step_count,
            goal_changed=env.goal_changed_this_step,
        )

        should_switch = False
        if natural_term:
            should_switch = True
            reason = "natural"
        elif strategy_term and active_option.target_goal != current_goal:
            should_switch = True
            reason = "strategy"

        if should_switch:
            print(f"  [{reason.upper()}] Step {step}: {active_option.name} → ", end="")
            active_option = meta_policy.select_option(
                grid_state, current_goal, options
            )
            print(f"{active_option.name}")
            option_step_count = 0

        # Action
        action = active_option.policy(grid_state)
        action_names = {0: "turn_left", 1: "turn_right", 2: "move_forward", 3: "pickup", 4: "drop"}
        action_name = action_names.get(action, f"action_{action}")

        obs, reward, terminated, truncated, info = env.step(action)
        option_step_count += 1
        done = terminated or truncated

        if args.save_gif:
            frames.append(env.render())

        # Print step info with human-readable direction & action
        dir_names = {0: "right", 1: "down", 2: "left", 3: "up"}
        dir_str = dir_names.get(info.get("agent_dir", 0), str(info.get("agent_dir")))
        goal_marker = " ← GOAL CHANGED!" if info.get("goal_changed") else ""

        print(
            f"  Step {step:3d} | pos={info.get('agent_pos')} dir={dir_str:<5s} | "
            f"action={action_name:<12s} | option={active_option.name} | "
            f"goal={current_goal} | M={mismatch:.2f} | reward={reward:.1f}{goal_marker}"
        )

        if args.ascii:
            print(render_ascii(env))
            print()

        step += 1

    status = "SUCCESS" if terminated and reward > 0 else "TIMEOUT"
    print(f"\nEpisode ended: {status} after {step} steps")

    if args.save_gif and frames:
        try:
            from PIL import Image
            out_dir = Path("results")
            out_dir.mkdir(parents=True, exist_ok=True)
            gif_path = out_dir / "episode_animation.gif"
            imgs = [Image.fromarray(f) for f in frames if f is not None]
            if imgs:
                imgs[0].save(
                    gif_path,
                    save_all=True,
                    append_images=imgs[1:],
                    duration=300,
                    loop=0,
                )
                print(f"Saved episode animation GIF to {gif_path}")
        except Exception as e:
            print(f"Could not save GIF: {e}")

    env.close()


if __name__ == "__main__":
    main()
