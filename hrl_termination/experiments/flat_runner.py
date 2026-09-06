"""Evaluation runner for the flat goal-conditioned DQN baseline.

The flat policy acts directly on the current external goal at every primitive
timestep. It creates no options and makes no termination decisions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv
from hrl_termination.envs.goal_change_generator import (
    ChangeFrequency,
    ChangeSeverity,
    TriggerMode,
)
from hrl_termination.experiments.configs import ExperimentConfig
from hrl_termination.logging.episode_logger import (
    EpisodeLogger,
    EpisodeRecord,
    GoalChangeRecord,
    StepRecord,
)
from hrl_termination.logging.metrics import AggregateMetrics, MetricsComputer
from hrl_termination.oracle.clairvoyant_oracle import run_clairvoyant_oracle


FLAT_AGENT_NAME = "flat_goal_conditioned_dqn"


class FlatExperimentRunner:
    """Evaluate a trained flat DQN under the configured dynamic-goal process."""

    def __init__(self, config: ExperimentConfig, checkpoint_path: str):
        self.config = config
        checkpoint = Path(checkpoint_path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Flat DQN checkpoint not found: {checkpoint}")
        self.checkpoint_path = checkpoint
        self.agent = GoalConditionedDQN.load(checkpoint)
        self.agent.set_tie_breaking(config.tie_margin, seed=config.seed)
        if self.agent.grid_size != config.grid_size or len(self.agent.goal_names) != config.num_keys:
            raise ValueError("Flat DQN checkpoint grid_size/num_keys does not match the experiment config.")
        self.logger = EpisodeLogger(output_dir=config.output_dir)
        self._goal_change_config = {
            "mode": TriggerMode(config.goal_change_mode),
            "severity": ChangeSeverity(config.change_severity),
            "frequency": ChangeFrequency.SINGLE if config.num_switches == 1 else ChangeFrequency.MULTI,
            "fixed_change_step": config.goal_change_step,
            "random_window": config.goal_change_window,
            "selection_reference": config.goal_selection_reference,
            "max_switches": config.num_switches,
            "decoy_duration": config.decoy_duration,
        }

    def run(self) -> AggregateMetrics:
        """Evaluate the flat DQN across the configured number of episodes."""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        config_data = self.config.to_dict()
        config_data.update({
            "agent_type": FLAT_AGENT_NAME,
            "flat_dqn_checkpoint": str(self.checkpoint_path),
        })
        with open(output_dir / "config.json", "w") as handle:
            json.dump(config_data, handle, indent=2, default=str)

        episodes = [self._run_episode(index) for index in range(self.config.num_episodes)]
        metrics = MetricsComputer.compute(
            episodes,
            termination_strategy=FLAT_AGENT_NAME,
            mismatch_type="not_applicable",
        )
        with open(output_dir / "metrics.json", "w") as handle:
            json.dump(metrics.to_dict(), handle, indent=2)
        return metrics

    def _run_episode(self, episode_id: int) -> EpisodeRecord:
        config = self.config
        episode_seed = config.seed + episode_id
        env = DynamicGoalEnv(
            grid_size=config.grid_size,
            num_keys=config.num_keys,
            key_positions=config.key_positions,
            layout=config.layout,
            key_placement=config.key_placement,
            max_steps=config.max_steps,
            goal_change_config=self._goal_change_config,
            seed=episode_seed,
        )
        _, info = env.reset(seed=episode_seed)
        initial_goal = info["current_goal"]
        initial_agent_pos = tuple(env.agent_pos)
        self.logger.start_episode(
            episode_id=episode_id,
            initial_goal=initial_goal,
            termination_strategy=FLAT_AGENT_NAME,
            mismatch_type="not_applicable",
            track_option_waste=False,
        )

        done = False
        total_reward = 0.0
        first_goal_change_step = None
        agent_pos_at_change = None
        last_reward = 0.0
        prev_action: int | None = None

        while not done:
            state = env.get_grid_state()
            state["prev_action"] = prev_action
            current_goal = env.current_goal
            action = self.agent.act(state, current_goal)
            _, reward, terminated, truncated, info = env.step(action)
            prev_action = action
            total_reward += reward
            last_reward = reward
            done = terminated or truncated

            if info.get("goal_changed", False):
                event = info["goal_change_event"]
                if event is not None:
                    self.logger.log_goal_change(GoalChangeRecord(
                        step=env.step_count,
                        old_goal=event.old_goal,
                        new_goal=event.new_goal,
                        severity=event.severity.value,
                        is_decoy=event.is_decoy,
                    ))
                    if first_goal_change_step is None:
                        first_goal_change_step = env.step_count
                        agent_pos_at_change = tuple(info["agent_pos"])

            self.logger.log_step(StepRecord(
                step=env.step_count,
                agent_pos=tuple(info["agent_pos"]),
                agent_dir=info["agent_dir"],
                active_option="FlatGoalConditionedDQN",
                current_goal=current_goal,
                goal_changed=info.get("goal_changed", False),
                change_type=info["goal_change_event"].severity.value
                if info.get("goal_change_event") else None,
                action_taken=action,
                reward=reward,
                done=done,
            ))

        # Regret is measured in primitive agent actions against the clairvoyant
        # action-level oracle, matching ExperimentRunner so the flat and option
        # agents in a matched comparison are on the same scale.
        oracle = run_clairvoyant_oracle(
            config=config,
            episode_seed=episode_seed,
            goal_change_config=self._goal_change_config,
        )
        record = self.logger.end_episode(
            success=terminated and last_reward > 0,
            total_reward=total_reward,
            oracle_steps=oracle.total_steps,
            oracle_steps_after_change=oracle.steps_after_change,
        )
        env.close()
        return record
