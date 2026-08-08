"""Matched evaluation of flat RL, BFS options, and learned RL options."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Dict

from hrl_termination.experiments.configs import ExperimentConfig
from hrl_termination.experiments.flat_runner import FlatExperimentRunner
from hrl_termination.experiments.runner import ExperimentRunner
from hrl_termination.logging.metrics import AggregateMetrics


class AgentComparisonRunner:
    """Run all control conditions on identical seeded dynamic-goal episodes.

    Exact pairing requires the goal change time and replacement target to be
    independent of an individual agent's trajectory. Therefore this runner
    requires a fixed/uniform schedule and selects severity-aware replacement
    goals relative to the shared initial agent position.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        flat_checkpoint: str,
        option_checkpoint: str,
        output_dir: str,
    ):
        if config.goal_change_mode == "progress_conditioned":
            raise ValueError(
                "Matched comparison does not support progress_conditioned goal changes; "
                "their timing depends on the evaluated agent's trajectory."
            )
        self.config = replace(config, goal_selection_reference="initial_agent")
        self.flat_checkpoint = flat_checkpoint
        self.option_checkpoint = option_checkpoint
        self.output_dir = Path(output_dir)

    def run(self) -> Dict[str, AggregateMetrics]:
        """Evaluate the three policies and write a combined metrics file."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        flat_config = replace(self.config, output_dir=str(self.output_dir / "flat_rl"))
        bfs_config = replace(
            self.config,
            intra_option_policy="bfs",
            dqn_checkpoint=None,
            output_dir=str(self.output_dir / "bfs_options"),
        )
        rl_options_config = replace(
            self.config,
            intra_option_policy="dqn",
            dqn_checkpoint=self.option_checkpoint,
            output_dir=str(self.output_dir / "rl_options"),
        )

        results = {
            "flat_rl": FlatExperimentRunner(flat_config, self.flat_checkpoint).run(),
            "bfs_options": ExperimentRunner(bfs_config).run(),
            "rl_options": ExperimentRunner(rl_options_config).run(),
        }
        payload = {
            "comparison_protocol": {
                "paired_episode_seeds": True,
                "goal_selection_reference": "initial_agent",
                "goal_change_mode": self.config.goal_change_mode,
                "termination_strategy_for_options": self.config.termination_strategy,
            },
            "config": self.config.to_dict(),
            "metrics": {name: metrics.to_dict() for name, metrics in results.items()},
        }
        with open(self.output_dir / "comparison_metrics.json", "w") as handle:
            json.dump(payload, handle, indent=2)
        return results
