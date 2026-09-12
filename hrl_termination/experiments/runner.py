"""
Experiment runner: main episode loop.

Implements the episode structure from the proposal (Section 8.3):
1. Reset environment → initial goal g_1
2. Meta-policy selects o_1 = NavigateTo(g_1)
3. For each step:
   a. Goal-change generator: check if g changes
   b. Compute M(s, o, g)
   c. Evaluate β(s, o, g) → should_terminate?
   d. If terminate: meta-policy reselects
   e. Execute primitive action from active option's π_o
   f. Log step data
4. Compute episode metrics
5. Log episode summary

Reference: hrl_report.tex Section 8.3 — Episode Structure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Type

import numpy as np
from tqdm import tqdm

from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv, GOAL_COLORS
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
    OptionSwitchRecord,
    StepRecord,
)
from hrl_termination.logging.metrics import AggregateMetrics, MetricsComputer
from hrl_termination.logging.roc import option_invalidation_flags
from hrl_termination.mismatch.base_mismatch import MismatchDetector
from hrl_termination.mismatch.geometric import GeometricMismatch
from hrl_termination.mismatch.goal_identity import GoalIdentityMismatch
from hrl_termination.mismatch.predictive import PredictiveMismatch
from hrl_termination.mismatch.value_based import ValueBasedMismatch
from hrl_termination.options.meta_policy import GreedyMetaPolicy
from hrl_termination.options.navigate_to import NavigateToOption
from hrl_termination.options.rl_navigate_to import RLNavigateToOption
from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
# ``BFSOracle`` remains available in hrl_termination.oracle for grid-cell
# diagnostics, but regret is measured with the action-level clairvoyant oracle.
from hrl_termination.oracle.clairvoyant_oracle import run_clairvoyant_oracle
from hrl_termination.termination.base_termination import TerminationStrategy
from hrl_termination.termination.deliberation_cost import DeliberationCostTermination
from hrl_termination.termination.fixed_duration import FixedDurationTermination
from hrl_termination.termination.goal_reached import GoalReachedTermination
from hrl_termination.termination.immediate import ImmediateTermination
from hrl_termination.termination.mismatch_threshold import MismatchThresholdTermination
from hrl_termination.termination.learned import LearnedTermination
from hrl_termination.termination.value_based import ValueBasedTermination


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def create_mismatch_detector(name: str) -> MismatchDetector:
    """Create a mismatch detector by name."""
    detectors = {
        "goal_identity": GoalIdentityMismatch,
        "geometric": GeometricMismatch,
        "value_based": ValueBasedMismatch,
        "predictive": PredictiveMismatch,
    }
    if name not in detectors:
        raise ValueError(
            f"Unknown mismatch type: {name}. "
            f"Available: {list(detectors.keys())}"
        )
    return detectors[name]()


def create_termination_strategy(
    name: str, config: ExperimentConfig
) -> TerminationStrategy:
    """Create a termination strategy by name."""
    if name == "fixed_duration":
        return FixedDurationTermination(fixed_steps=config.fixed_duration_steps)
    elif name == "goal_reached":
        return GoalReachedTermination()
    elif name == "immediate":
        return ImmediateTermination()
    elif name == "mismatch_threshold":
        return MismatchThresholdTermination(threshold=config.mismatch_threshold)
    elif name == "value_based":
        return ValueBasedTermination(deliberation_cost=config.deliberation_cost)
    elif name == "learned":
        checkpoint = getattr(config, "learned_checkpoint", None)
        # Without a checkpoint this silently evaluates a randomly initialised
        # network, which looks like a trained strategy in the results table.
        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError(
                "termination_strategy='learned' requires a trained checkpoint. "
                f"Got learned_checkpoint={checkpoint!r}. Train one with "
                "`python scripts/train_learned_termination.py`, then pass "
                "--learned_checkpoint <path>."
            )
        strategy = LearnedTermination(
            goal_colors=list(GOAL_COLORS[:config.num_keys]),
            grid_size=config.grid_size,
            hidden_dim=64,
            deliberation_cost=config.deliberation_cost,
            checkpoint_path=checkpoint,
        )
        if (
            strategy.training_estimator
            != LearnedTermination.SCIENTIFIC_TRAINING_ESTIMATOR
        ):
            raise ValueError(
                f"Learned checkpoint {checkpoint} uses unsupported training "
                f"estimator {strategy.training_estimator!r}; retrain it with "
                "the current train_learned_termination.py pipeline."
            )
        return strategy
    elif name == "deliberation_cost":
        return DeliberationCostTermination(
            base_cost=config.deliberation_cost,
            step_penalty=config.deliberation_step_penalty,
            switch_penalty=config.deliberation_switch_penalty,
        )
    else:
        raise ValueError(
            f"Unknown termination strategy: {name}. "
            f"Available: fixed_duration, goal_reached, immediate, "
            f"mismatch_threshold, value_based, learned, deliberation_cost"
        )


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

class ExperimentRunner:
    """
    Main experiment loop.

    Runs episodes with a configured environment, mismatch detector,
    termination strategy, and meta-policy. Logs results and computes
    aggregate metrics.

    Parameters
    ----------
    config : ExperimentConfig
        Full experiment configuration.
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.logger = EpisodeLogger(output_dir=config.output_dir)

        # Build goal-change config dict
        self._goal_change_config = {
            "mode": TriggerMode(config.goal_change_mode),
            "severity": ChangeSeverity(config.change_severity),
            "frequency": ChangeFrequency.SINGLE if config.num_switches == 1
            else ChangeFrequency.MULTI,
            "fixed_change_step": config.goal_change_step,
            "random_window": config.goal_change_window,
            "progress_threshold": getattr(config, "progress_threshold", 0.5),
            "anchor_fraction": getattr(config, "anchor_fraction", 0.5),
            "anchor_window": getattr(config, "anchor_window", (0.25, 0.75)),
            "selection_reference": config.goal_selection_reference,
            "max_switches": config.num_switches,
            "decoy_duration": config.decoy_duration,
        }

        # Create components
        self.mismatch_detector = create_mismatch_detector(config.mismatch_type)
        self.termination_strategy = create_termination_strategy(
            config.termination_strategy, config
        )
        self.meta_policy = GreedyMetaPolicy()
        self.navigation_agent: Optional[GoalConditionedDQN] = None
        if config.intra_option_policy == "dqn":
            if not config.dqn_checkpoint or not Path(config.dqn_checkpoint).is_file():
                raise FileNotFoundError(
                    "A trained DQN checkpoint is required for intra_option_policy='dqn'. "
                    "Train one first, e.g. `python scripts/train_navigation_dqn.py`, "
                    "or explicitly use --intra_option_policy bfs for the diagnostic baseline."
                )
            self.navigation_agent = GoalConditionedDQN.load(config.dqn_checkpoint)
            self.navigation_agent.set_tie_breaking(config.tie_margin, seed=config.seed)
            if self.navigation_agent.grid_size != config.grid_size or len(self.navigation_agent.goal_names) != config.num_keys:
                raise ValueError("DQN checkpoint grid_size/num_keys does not match the experiment config.")
        elif config.intra_option_policy != "bfs":
            raise ValueError("intra_option_policy must be 'dqn' or 'bfs'.")

    def run(self) -> AggregateMetrics:
        """
        Run all episodes and return aggregate metrics.

        Returns
        -------
        AggregateMetrics
            Aggregated results across all episodes.
        """
        # Save config
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "config.json", "w") as f:
            json.dump(self.config.to_dict(), f, indent=2, default=str)

        # Run episodes
        episodes: List[EpisodeRecord] = []
        iterator = range(self.config.num_episodes)
        if self.config.verbose:
            iterator = tqdm(iterator, desc=self.termination_strategy.name)

        for ep_idx in iterator:
            record = self._run_episode(ep_idx)
            episodes.append(record)

        # Compute aggregate metrics
        metrics = MetricsComputer.compute(
            episodes,
            termination_strategy=self.termination_strategy.name,
            mismatch_type=self.mismatch_detector.name,
        )

        # Save metrics
        with open(output_dir / "metrics.json", "w") as f:
            json.dump(metrics.to_dict(), f, indent=2)

        # Per-severity breakdown
        # reported separately for conflicting vs. compatible changes).
        by_severity = MetricsComputer.compute_by_severity(
            episodes,
            termination_strategy=self.termination_strategy.name,
            mismatch_type=self.mismatch_detector.name,
        )
        with open(output_dir / "metrics_by_severity.json", "w") as f:
            json.dump(
                {sev: m.to_dict() for sev, m in by_severity.items()},
                f,
                indent=2,
            )
        self._print_detection_delay_by_severity(by_severity)

        return metrics

    @staticmethod
    def _print_detection_delay_by_severity(
        by_severity: Dict[str, AggregateMetrics],
    ) -> None:
        """Print detection delay and both false-positive views per severity."""
        if not by_severity:
            return
        print(
            "\n  Detection delay by change severity (mean ± std, steps after t*). "
            "Rates are option-validity based; the severity-name view follows in "
            "brackets:"
        )
        for severity in ("conflicting", "compatible", "decoy", "no_change"):
            m = by_severity.get(severity)
            if m is None:
                continue
            print(
                f"    {severity:<12} n={m.num_episodes:<5} "
                f"delay={m.detection_delay_mean:6.2f} ± {m.detection_delay_std:<6.2f} "
                f"detected={m.detection_rate:6.1%} "
                f"[{m.detection_rate_by_severity:6.1%}]  "
                f"detection_fp={m.detection_false_positive_rate:6.1%} "
                f"[{m.detection_false_positive_rate_by_severity:6.1%}]  "
                f"decision_fp={m.decision_false_positive_rate:6.1%} "
                f"[{m.decision_false_positive_rate_by_severity:6.1%}]  "
                f"invalidated={m.num_invalidating_episodes}/"
                f"{m.num_invalidating_episodes + m.num_non_invalidating_episodes}"
            )
        conflicting = by_severity.get("conflicting")
        compatible = by_severity.get("compatible")
        decoy = by_severity.get("decoy")
        notes = []
        if conflicting is not None:
            notes.append(
                f"{conflicting.num_conflicting_not_invalidating} 'conflicting' "
                "changes left the running option valid"
            )
        if compatible is not None:
            notes.append(
                f"{compatible.num_compatible_invalidating} 'compatible' changes "
                "removed the pursued goal"
            )
        if decoy is not None:
            notes.append(
                f"{decoy.num_decoy_announced_invalidating} decoy announcements "
                "hid the pursued goal without changing what is rewarded"
            )
        if notes:
            print("    Severity vs validity: " + "; ".join(notes))

    def _run_episode(self, episode_id: int) -> EpisodeRecord:
        """Run one episode with post-transition M/beta decisions.

        The option named in a step record is always the option that produced the
        recorded primitive action.  Goal, mismatch, validity, and termination
        are all evaluated on the resulting state.  This is the same event-time
        convention as the multi-item benchmark and permits delay zero at t*.
        """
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
        obs, info = env.reset(seed=episode_seed)
        initial_goal = info["current_goal"]
        grid_state = env.get_grid_state()
        if self.navigation_agent is not None:
            # Reset the episode-specific tie stream so previous episodes cannot
            # leak stochastic evaluation state into this rollout.
            self.navigation_agent.set_tie_breaking(
                config.tie_margin, seed=episode_seed
            )
            options = {
                color: RLNavigateToOption(color, self.navigation_agent)
                for color in env.goal_colors
            }
        else:
            options = {
                color: NavigateToOption(target_color=color)
                for color in env.goal_colors
            }
        self.termination_strategy.reset()
        active_option = self.meta_policy.select_option(
            grid_state, initial_goal, options
        )
        self.logger.start_episode(
            episode_id=episode_id,
            initial_goal=initial_goal,
            termination_strategy=self.termination_strategy.name,
            mismatch_type=self.mismatch_detector.name,
        )

        done = False
        total_reward = 0.0
        reward = 0.0
        option_step_count = 0
        first_goal_change_step: Optional[int] = None
        change_severity: Optional[str] = None
        change_is_decoy = False
        change_detour: Optional[int] = None
        saw_change = False
        saw_real_change = False
        deliberation_cost_paid = 0.0

        while not done:
            pre_state = env.get_grid_state()
            executing_option = active_option
            action = executing_option.policy(pre_state)
            obs, reward, terminated, truncated, info = env.step(action)
            option_step_count += 1
            total_reward += reward
            done = terminated or truncated
            grid_state = env.get_grid_state()
            current_goal = env.current_goal

            if info.get("goal_changed", False):
                event = info.get("goal_change_event")
                if event is not None:
                    self.logger.log_goal_change(GoalChangeRecord(
                        step=env.step_count,
                        old_goal=event.old_goal,
                        new_goal=event.new_goal,
                        severity=event.severity.value,
                        is_decoy=event.is_decoy,
                        detour=getattr(event, "detour", None),
                    ))
                    saw_change = True
                    saw_real_change = saw_real_change or not bool(event.is_decoy)
                    if first_goal_change_step is None:
                        first_goal_change_step = env.step_count
                        change_severity = event.severity.value
                        change_is_decoy = bool(event.is_decoy)
                        change_detour = getattr(event, "detour", None)

            after_change = (
                first_goal_change_step is not None
                and env.step_count >= first_goal_change_step
            )
            invalidated_true, invalidated_announced = option_invalidation_flags(
                executing_option.target_goal, grid_state, env
            )
            mismatch = self.mismatch_detector.compute(
                grid_state, executing_option, current_goal
            )
            mismatch_above_threshold = mismatch > config.mismatch_threshold
            if mismatch_above_threshold:
                self.logger.log_mismatch_detection(env.step_count)

            natural_termination = executing_option.termination(grid_state) >= 1.0
            strategy_termination = False
            if not done and not natural_termination:
                strategy_termination = self.termination_strategy.should_terminate(
                    state=grid_state,
                    active_option=executing_option,
                    current_goal=current_goal,
                    mismatch_signal=mismatch,
                    step_count=option_step_count,
                    goal_changed=env.goal_changed_this_step,
                )

            should_switch = False
            switch_reason = ""
            if not done and natural_termination:
                should_switch, switch_reason = True, "natural"
            elif (
                not done
                and strategy_termination
                and executing_option.target_goal != current_goal
            ):
                should_switch, switch_reason = True, "termination_strategy"

            self.logger.log_step(StepRecord(
                step=env.step_count,
                agent_pos=info.get("agent_pos", (0, 0)),
                agent_dir=info.get("agent_dir", 0),
                active_option=executing_option.name,
                current_goal=current_goal,
                goal_changed=info.get("goal_changed", False),
                change_type=(
                    info["goal_change_event"].severity.value
                    if info.get("goal_change_event") else None
                ),
                mismatch_score=mismatch,
                termination_triggered=should_switch,
                action_taken=action,
                reward=reward,
                done=done,
                after_change=after_change,
                option_invalidated_true=invalidated_true,
                option_invalidated_announced=invalidated_announced,
                severity=change_severity if after_change else None,
                is_decoy=change_is_decoy if after_change else False,
                detour=change_detour if after_change else None,
                mismatch_above_threshold=mismatch_above_threshold,
                strategy_termination=(switch_reason == "termination_strategy"),
            ))

            if should_switch:
                if switch_reason == "termination_strategy":
                    deliberation_cost_paid += config.deliberation_cost
                active_option = self.meta_policy.select_option(
                    grid_state, current_goal, options
                )
                option_step_count = 0
                self.logger.log_option_switch(OptionSwitchRecord(
                    step=env.step_count,
                    old_option=executing_option.name,
                    new_option=active_option.name,
                    reason=switch_reason,
                ))

        oracle_result = run_clairvoyant_oracle(
            config=config,
            episode_seed=episode_seed,
            goal_change_config=self._goal_change_config,
        )
        only_decoys = saw_change and not saw_real_change
        static_episode = (
            first_goal_change_step is None and oracle_result.change_step is None
        )
        matched_anchor = (
            config.goal_change_mode in ("anchored", "anchored_random")
            and oracle_result.clairvoyant_schedule
            and first_goal_change_step == oracle_result.change_step
            and env.true_goal == oracle_result.final_goal
        )
        oracle_eligible = bool(
            oracle_result.success
            and env.true_goal == oracle_result.final_goal
            and (only_decoys or static_episode or matched_anchor)
        )
        record = self.logger.end_episode(
            success=terminated and reward > 0,
            total_reward=total_reward,
            oracle_steps=oracle_result.total_steps,
            deliberation_cost_paid=deliberation_cost_paid,
            oracle_steps_after_change=(
                oracle_result.steps_after_change if oracle_eligible else 0
            ),
            oracle_eligible=oracle_eligible,
        )
        env.close()
        return record

    def _run_episode_pre_transition_legacy(self, episode_id: int) -> EpisodeRecord:
        """Run a single episode following the proposal's structure."""
        config = self.config
        episode_seed = config.seed + episode_id

        # Create environment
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

        # Reset
        obs, info = env.reset(seed=episode_seed)
        initial_goal = info["current_goal"]
        grid_state = env.get_grid_state()

        # Create options library
        if self.navigation_agent is not None:
            options = {color: RLNavigateToOption(color, self.navigation_agent) for color in env.goal_colors}
        else:
            # Kept solely as a reproducible diagnostic / oracle-style baseline.
            options = {color: NavigateToOption(target_color=color) for color in env.goal_colors}

        # Reset termination strategy
        self.termination_strategy.reset()

        # Select initial option
        active_option = self.meta_policy.select_option(
            grid_state, initial_goal, options
        )

        # Start logging
        self.logger.start_episode(
            episode_id=episode_id,
            initial_goal=initial_goal,
            termination_strategy=self.termination_strategy.name,
            mismatch_type=self.mismatch_detector.name,
        )

        # Episode loop
        done = False
        total_reward = 0.0
        option_step_count = 0
        first_goal_change_step = None
        change_severity: Optional[str] = None
        change_is_decoy = False
        change_detour: Optional[int] = None
        deliberation_cost_paid = 0.0

        while not done:
            grid_state = env.get_grid_state()
            current_goal = env.current_goal

            # Ground truth for the labels, taken on the option that is running
            # when M is computed (before any switch this step): whether its
            # target still serves the objective that earns reward, and the one
            # the environment announces.  A decoy moves only the announcement,
            # so the two disagree inside a decoy window.
            after_change = first_goal_change_step is not None
            invalidated_true, invalidated_announced = option_invalidation_flags(
                active_option.target_goal, grid_state, env
            )

            # Compute mismatch
            mismatch = self.mismatch_detector.compute(
                grid_state, active_option, current_goal
            )

            # Check if mismatch crosses threshold
            mismatch_above_threshold = mismatch > config.mismatch_threshold
            if mismatch_above_threshold:
                self.logger.log_mismatch_detection(env.step_count)

            # --- Termination logic ---
            # 1. Check if the option has naturally completed (β_o fires)
            natural_termination = active_option.termination(grid_state) >= 1.0

            # 2. Evaluate the objective-aware termination strategy β(s,o,g)
            strategy_termination = self.termination_strategy.should_terminate(
                state=grid_state,
                active_option=active_option,
                current_goal=current_goal,
                mismatch_signal=mismatch,
                step_count=option_step_count,
                goal_changed=env.goal_changed_this_step,
            )

            # 3. Decide whether to switch options:
            #    - Natural termination: ALWAYS reselect (option is done)
            #    - Strategy termination + goal mismatch: reselect to new goal
            should_switch = False
            switch_reason = ""

            if natural_termination:
                # Option completed its sub-goal — always reselect
                should_switch = True
                switch_reason = "natural"
            elif strategy_termination and active_option.target_goal != current_goal:
                # Strategy says terminate and we're targeting the wrong goal
                should_switch = True
                switch_reason = "termination_strategy"

            if should_switch:
                if switch_reason == "termination_strategy":
                    deliberation_cost_paid += config.deliberation_cost

                old_option_name = active_option.name
                active_option = self.meta_policy.select_option(
                    grid_state, current_goal, options
                )
                option_step_count = 0

                self.logger.log_option_switch(OptionSwitchRecord(
                    step=env.step_count,
                    old_option=old_option_name,
                    new_option=active_option.name,
                    reason=switch_reason,
                ))

            # Execute primitive action
            action = active_option.policy(grid_state)
            obs, reward, terminated, truncated, info = env.step(action)
            option_step_count += 1
            total_reward += reward
            done = terminated or truncated

            # Log goal change if it happened
            if info.get("goal_changed", False):
                event = info["goal_change_event"]
                if event is not None:
                    self.logger.log_goal_change(GoalChangeRecord(
                        step=env.step_count,
                        old_goal=event.old_goal,
                        new_goal=event.new_goal,
                        severity=event.severity.value,
                        is_decoy=event.is_decoy,
                        detour=getattr(event, "detour", None),
                    ))
                    if first_goal_change_step is None:
                        first_goal_change_step = env.step_count
                        change_severity = event.severity.value
                        change_is_decoy = bool(event.is_decoy)
                        change_detour = getattr(event, "detour", None)

            # Log step
            self.logger.log_step(StepRecord(
                step=env.step_count,
                agent_pos=info.get("agent_pos", (0, 0)),
                agent_dir=info.get("agent_dir", 0),
                active_option=active_option.name,
                current_goal=current_goal,
                goal_changed=info.get("goal_changed", False),
                change_type=info["goal_change_event"].severity.value
                    if info.get("goal_change_event") else None,
                mismatch_score=mismatch,
                termination_triggered=should_switch,
                action_taken=action,
                reward=reward,
                done=done,
                after_change=after_change,
                option_invalidated_true=invalidated_true,
                option_invalidated_announced=invalidated_announced,
                severity=change_severity if after_change else None,
                is_decoy=change_is_decoy if after_change else False,
                detour=change_detour if after_change else None,
                mismatch_above_threshold=mismatch_above_threshold,
                strategy_termination=(switch_reason == "termination_strategy"),
            ))

        # Oracle steps for regret, in *primitive agent actions*: a clairvoyant
        # action-level rollout on an identically seeded environment. The old
        # grid-cell BFSOracle is still importable but is no longer the regret
        # baseline — it counted cells, not turns, so regret mixed units.
        oracle_result = run_clairvoyant_oracle(
            config=config,
            episode_seed=episode_seed,
            goal_change_config=self._goal_change_config,
        )

        # End episode
        record = self.logger.end_episode(
            success=terminated and reward > 0,
            total_reward=total_reward,
            oracle_steps=oracle_result.total_steps,
            deliberation_cost_paid=deliberation_cost_paid,
            oracle_steps_after_change=oracle_result.steps_after_change,
        )

        env.close()
        return record
