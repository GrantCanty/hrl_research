"""
Experiment configuration dataclasses.

Defines ExperimentConfig (single-run) and SweepConfig (parameter sweep).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""

    # Environment
    grid_size: int = 13
    num_keys: int = 6
    key_positions: str = "random"       # or list of (x,y) tuples
    layout: str = "four_rooms"          # "open" | "four_rooms"
    key_placement: str = "uniform"      # "uniform" | "rooms"
    max_steps: int = 150

    # Goal change
    # "fixed_step" | "uniform_random" | "anchored" | "anchored_random"
    goal_change_mode: str = "progress_conditioned"
    goal_change_step: int = 25
    goal_change_window: Tuple[int, int] = (10, 50)
    # Fraction of the BFS distance to the original goal the agent must cover
    # before a progress-conditioned change fires.
    progress_threshold: float = 0.5
    # Fraction of the reset action distance to the original goal at which an
    # anchored change fires, and the window anchored_random draws it from.
    anchor_fraction: float = 0.5
    anchor_window: Tuple[float, float] = (0.25, 0.75)
    goal_selection_reference: str = "initial_agent"  # seed-determined interventions; "current_agent" follows the evaluated agent
    change_severity: str = "conflicting"  # "compatible" | "decoy"
    num_switches: int = 1
    decoy_duration: int = 5

    # Mismatch
    mismatch_type: str = "goal_identity"  # "geometric" | "value_based" | "predictive"
    mismatch_threshold: float = 0.5

    # Termination
    termination_strategy: str = "fixed_duration"
    fixed_duration_steps: int = 50
    deliberation_cost: float = 2.0
    deliberation_step_penalty: float = 0.1
    deliberation_switch_penalty: float = 1.0

    # Intra-option policy. ``dqn`` requires a compatible checkpoint.
    intra_option_policy: str = "dqn"  # "dqn" | "bfs" (debug baseline only)
    dqn_checkpoint: Optional[str] = "checkpoints/navigation_dqn.pt"
    learned_checkpoint: Optional[str] = None
    # Random tie-breaking margin (Q units) for the DQN policy; 0 = argmax.
    tie_margin: float = 0.05

    # Experiment
    num_episodes: int = 500
    seed: int = 42
    output_dir: str = "results/"

    # Logging
    log_steps: bool = False     # Log per-step data (can be large)
    verbose: bool = False

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "grid_size": self.grid_size,
            "num_keys": self.num_keys,
            "key_positions": self.key_positions,
            "layout": self.layout,
            "key_placement": self.key_placement,
            "max_steps": self.max_steps,
            "goal_change_mode": self.goal_change_mode,
            "goal_change_step": self.goal_change_step,
            "goal_change_window": self.goal_change_window,
            "progress_threshold": self.progress_threshold,
            "anchor_fraction": self.anchor_fraction,
            "anchor_window": self.anchor_window,
            "goal_selection_reference": self.goal_selection_reference,
            "change_severity": self.change_severity,
            "num_switches": self.num_switches,
            "decoy_duration": self.decoy_duration,
            "mismatch_type": self.mismatch_type,
            "mismatch_threshold": self.mismatch_threshold,
            "termination_strategy": self.termination_strategy,
            "fixed_duration_steps": self.fixed_duration_steps,
            "deliberation_cost": self.deliberation_cost,
            "deliberation_step_penalty": self.deliberation_step_penalty,
            "deliberation_switch_penalty": self.deliberation_switch_penalty,
            "intra_option_policy": self.intra_option_policy,
            "dqn_checkpoint": self.dqn_checkpoint,
            "learned_checkpoint": self.learned_checkpoint,
            "tie_margin": self.tie_margin,
            "num_episodes": self.num_episodes,
            "seed": self.seed,
            "output_dir": self.output_dir,
        }


@dataclass
class SweepConfig:
    """
    Configuration for a parameter sweep.

    Each field is a list of values to sweep over. The sweep runner
    generates the Cartesian product of all parameter lists.
    Single-element lists fix that parameter.
    """

    termination_strategies: List[str] = field(default_factory=lambda: [
        "fixed_duration", "goal_reached", "immediate", "mismatch_threshold",
        "value_based", "learned", "deliberation_cost",
    ])
    deliberation_costs: List[float] = field(default_factory=lambda: [0, 1, 2, 3, 5, 10])
    mismatch_types: List[str] = field(default_factory=lambda: [
        "goal_identity", "geometric", "value_based", "predictive",
    ])
    mismatch_thresholds: List[float] = field(default_factory=lambda: [0.3, 0.5, 0.7])
    change_severities: List[str] = field(default_factory=lambda: [
        "conflicting", "compatible", "decoy",
    ])

    # Fixed parameters (not swept)
    grid_size: int = 13
    num_keys: int = 6
    layout: str = "four_rooms"
    key_placement: str = "uniform"
    max_steps: int = 150
    goal_change_mode: str = "progress_conditioned"
    goal_change_step: int = 25
    progress_threshold: float = 0.5
    anchor_fraction: float = 0.5
    anchor_window: Tuple[float, float] = (0.25, 0.75)
    goal_selection_reference: str = "initial_agent"
    num_episodes: int = 500
    base_seed: int = 42
    output_dir: str = "results/sweep"

    # Shared learned intra-option policy used by every sweep configuration.
    intra_option_policy: str = "dqn"
    dqn_checkpoint: Optional[str] = "checkpoints/navigation_dqn.pt"
    # Required when "learned" is among the swept termination strategies.
    learned_checkpoint: Optional[str] = None
    tie_margin: float = 0.05

    # Parallelism
    max_parallel_configs: int = 8
    parallel_episodes_per_config: int = 4

    # Strategies whose *decision* consumes the mismatch signal, and which
    # therefore have to be evaluated at every threshold in the grid.  For every
    # other strategy τ only affects the logged detection statistics, so a single
    # representative value is run instead of multiplying the grid.
    THRESHOLD_CONSUMING_STRATEGIES = ("mismatch_threshold",)

    def _thresholds_for(self, strategy: str) -> List[float]:
        """τ values worth running for ``strategy`` (see the note above)."""
        if strategy in self.THRESHOLD_CONSUMING_STRATEGIES:
            return list(self.mismatch_thresholds)
        return list(self.mismatch_thresholds[:1]) or [0.5]

    def generate_configs(self) -> List[ExperimentConfig]:
        """
        Generate all ExperimentConfig instances from the sweep grid.

        Returns a list of configs, one per combination.
        Strategies that don't use certain parameters skip irrelevant
        combinations (e.g., fixed_duration doesn't sweep deliberation_cost,
        and only detector-consuming strategies sweep mismatch_thresholds).
        """
        configs = []
        config_index = 0

        for severity in self.change_severities:
            for mismatch_type in self.mismatch_types:
                for strategy in self.termination_strategies:
                    # Determine which deliberation costs to sweep
                    if strategy in ("value_based", "deliberation_cost"):
                        costs = self.deliberation_costs
                    else:
                        costs = [0.0]  # Irrelevant for this strategy

                    for threshold in self._thresholds_for(strategy):
                        for cost in costs:
                            config = ExperimentConfig(
                                grid_size=self.grid_size,
                                num_keys=self.num_keys,
                                layout=self.layout,
                                key_placement=self.key_placement,
                                max_steps=self.max_steps,
                                goal_change_mode=self.goal_change_mode,
                                goal_change_step=self.goal_change_step,
                                progress_threshold=self.progress_threshold,
                                anchor_fraction=self.anchor_fraction,
                                anchor_window=self.anchor_window,
                                goal_selection_reference=self.goal_selection_reference,
                                change_severity=severity,
                                mismatch_type=mismatch_type,
                                mismatch_threshold=threshold,
                                termination_strategy=strategy,
                                deliberation_cost=cost,
                                intra_option_policy=self.intra_option_policy,
                                dqn_checkpoint=self.dqn_checkpoint,
                                learned_checkpoint=self.learned_checkpoint,
                                tie_margin=self.tie_margin,
                                num_episodes=self.num_episodes,
                                # Every configuration replays the same episode
                                # seeds.  Strategy/detector comparisons are
                                # paired by episode; config_index belongs only
                                # in the output path, never in task generation.
                                seed=self.base_seed,
                                output_dir=f"{self.output_dir}/config_{config_index:04d}",
                            )
                            configs.append(config)
                            config_index += 1

        return configs
