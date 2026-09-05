"""
Metrics computation for the HRL termination experiments.

Computes the proposal's evaluation dimensions:
- Detection delay (Student 1)
- False positive rate (Student 1)
- Wasted steps (Student 1)
- Switching frequency (Student 2)
- Episodic return & success rate (Student 2)
- Regret vs oracle (Student 2)
- Deliberation cost incurred (Student 2)

Reference: hrl_report.tex Section 9 — Student Split and Metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from hrl_termination.logging.episode_logger import EpisodeRecord


@dataclass
class AggregateMetrics:
    """Aggregated metrics across multiple episodes."""
    # Student 1 metrics
    detection_delay_mean: float = 0.0
    detection_delay_std: float = 0.0
    # Fraction of episodes *with a change* in which M crossed τ after t*. On a
    # conflicting-only slice this is the detection true-positive rate.
    detection_rate: float = 0.0
    # Detection FP: decoy/compatible episodes where M itself crossed τ after t*.
    detection_false_positive_rate: float = 0.0
    # Decision FP: decoy/compatible episodes where β actually fired a switch.
    decision_false_positive_rate: float = 0.0
    # Backwards-compatible alias of the decision rate (its original meaning).
    false_positive_rate: float = 0.0
    wasted_steps_mean: float = 0.0
    wasted_steps_std: float = 0.0
    oracle_steps_after_change_mean: float = 0.0
    wasted_steps_ratio: float = 0.0

    # Student 2 metrics
    switching_frequency_mean: float = 0.0
    switching_frequency_std: float = 0.0
    # Only reason == "termination_strategy" switches (natural option completions
    # excluded), i.e. the stability axis of the responsiveness-stability figure.
    strategy_switching_frequency_mean: float = 0.0
    strategy_switching_frequency_std: float = 0.0
    episodic_return_mean: float = 0.0
    episodic_return_std: float = 0.0
    success_rate: float = 0.0
    regret_mean: float = 0.0
    regret_std: float = 0.0
    deliberation_cost_mean: float = 0.0
    deliberation_cost_std: float = 0.0

    # Meta
    num_episodes: int = 0
    termination_strategy: str = ""
    mismatch_type: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "detection_delay_mean": self.detection_delay_mean,
            "detection_delay_std": self.detection_delay_std,
            "detection_rate": self.detection_rate,
            "detection_false_positive_rate": self.detection_false_positive_rate,
            "decision_false_positive_rate": self.decision_false_positive_rate,
            "false_positive_rate": self.false_positive_rate,
            "wasted_steps_mean": self.wasted_steps_mean,
            "wasted_steps_std": self.wasted_steps_std,
            "oracle_steps_after_change_mean": self.oracle_steps_after_change_mean,
            "wasted_steps_ratio": self.wasted_steps_ratio,
            "switching_frequency_mean": self.switching_frequency_mean,
            "switching_frequency_std": self.switching_frequency_std,
            "strategy_switching_frequency_mean": self.strategy_switching_frequency_mean,
            "strategy_switching_frequency_std": self.strategy_switching_frequency_std,
            "episodic_return_mean": self.episodic_return_mean,
            "episodic_return_std": self.episodic_return_std,
            "success_rate": self.success_rate,
            "regret_mean": self.regret_mean,
            "regret_std": self.regret_std,
            "deliberation_cost_mean": self.deliberation_cost_mean,
            "deliberation_cost_std": self.deliberation_cost_std,
            "num_episodes": self.num_episodes,
            "termination_strategy": self.termination_strategy,
            "mismatch_type": self.mismatch_type,
        }


class MetricsComputer:
    """
    Computes aggregate metrics from a list of episode records.

    Separates metrics by change severity (conflicting vs compatible vs decoy)
    for Student 1's false positive analysis.
    """

    @staticmethod
    def compute(
        episodes: List[EpisodeRecord],
        termination_strategy: str = "",
        mismatch_type: str = "",
    ) -> AggregateMetrics:
        """
        Compute aggregate metrics across episodes.

        Parameters
        ----------
        episodes : list of EpisodeRecord
            Episode records to aggregate.
        termination_strategy : str
            Name of the termination strategy for labelling.
        mismatch_type : str
            Name of the mismatch detector for labelling.

        Returns
        -------
        AggregateMetrics
        """
        if not episodes:
            return AggregateMetrics()

        n = len(episodes)

        # Detection delay
        delays = [
            ep.detection_delay for ep in episodes
            if ep.detection_delay is not None
        ]
        delay_mean = float(np.mean(delays)) if delays else 0.0
        delay_std = float(np.std(delays)) if delays else 0.0

        # Detection rate over episodes that actually had a goal change
        changed = [ep for ep in episodes if ep.goal_changes]
        detection_rate = (
            sum(1 for ep in changed if ep.detection_delay is not None) / len(changed)
            if changed else 0.0
        )

        # False positives are measured on episodes whose change was benign
        # (decoy or compatible) — the proposal's stability side.
        decoy_compatible = [
            ep for ep in episodes
            if any(gc.severity in ("decoy", "compatible")
                   for gc in ep.goal_changes)
        ]
        if decoy_compatible:
            # Detection FP (Student 1): M crossed the threshold after t*.
            detection_fps = sum(
                1 for ep in decoy_compatible
                if ep.detection_delay is not None
            )
            detection_fp_rate = detection_fps / len(decoy_compatible)

            # Decision FP (Student 2): β actually interrupted the option.
            decision_fps = sum(
                1 for ep in decoy_compatible
                if any(
                    (sw.get("reason") if isinstance(sw, dict) else getattr(sw, "reason", "")) == "termination_strategy"
                    for sw in ep.option_switches
                )
            )
            decision_fp_rate = decision_fps / len(decoy_compatible)
        else:
            detection_fp_rate = 0.0
            decision_fp_rate = 0.0

        # Wasted steps, and their ratio to the oracle's post-change optimum
        wasted = [ep.wasted_steps for ep in episodes]
        wasted_mean = float(np.mean(wasted))
        wasted_std = float(np.std(wasted))
        oracle_after = [
            getattr(ep, "oracle_steps_after_change", 0) for ep in episodes
        ]
        oracle_after_mean = float(np.mean(oracle_after)) if oracle_after else 0.0
        per_episode_ratios = [
            ep.wasted_steps / getattr(ep, "oracle_steps_after_change", 0)
            for ep in episodes
            if getattr(ep, "oracle_steps_after_change", 0) > 0
        ]
        wasted_ratio = (
            float(np.mean(per_episode_ratios)) if per_episode_ratios else 0.0
        )

        # Switching frequency: all switches, and strategy-triggered ones only
        switches = [len(ep.option_switches) for ep in episodes]
        switch_mean = float(np.mean(switches))
        switch_std = float(np.std(switches))

        strategy_switches = [
            sum(
                1 for sw in ep.option_switches
                if (sw.get("reason") if isinstance(sw, dict) else getattr(sw, "reason", "")) == "termination_strategy"
            )
            for ep in episodes
        ]
        strategy_switch_mean = float(np.mean(strategy_switches))
        strategy_switch_std = float(np.std(strategy_switches))

        # Episodic return
        returns = [ep.total_reward for ep in episodes]
        return_mean = float(np.mean(returns))
        return_std = float(np.std(returns))

        # Success rate
        successes = sum(1 for ep in episodes if ep.success)
        success_rate = successes / n

        # Regret
        regrets = [ep.regret for ep in episodes]
        regret_mean = float(np.mean(regrets))
        regret_std = float(np.std(regrets))

        # Deliberation cost
        delib_costs = [ep.deliberation_cost_paid for ep in episodes]
        delib_mean = float(np.mean(delib_costs))
        delib_std = float(np.std(delib_costs))

        return AggregateMetrics(
            detection_delay_mean=delay_mean,
            detection_delay_std=delay_std,
            detection_rate=detection_rate,
            detection_false_positive_rate=detection_fp_rate,
            decision_false_positive_rate=decision_fp_rate,
            false_positive_rate=decision_fp_rate,
            wasted_steps_mean=wasted_mean,
            wasted_steps_std=wasted_std,
            oracle_steps_after_change_mean=oracle_after_mean,
            wasted_steps_ratio=wasted_ratio,
            switching_frequency_mean=switch_mean,
            switching_frequency_std=switch_std,
            strategy_switching_frequency_mean=strategy_switch_mean,
            strategy_switching_frequency_std=strategy_switch_std,
            episodic_return_mean=return_mean,
            episodic_return_std=return_std,
            success_rate=success_rate,
            regret_mean=regret_mean,
            regret_std=regret_std,
            deliberation_cost_mean=delib_mean,
            deliberation_cost_std=delib_std,
            num_episodes=n,
            termination_strategy=termination_strategy,
            mismatch_type=mismatch_type,
        )

    @staticmethod
    def compute_by_severity(
        episodes: List[EpisodeRecord],
        termination_strategy: str = "",
        mismatch_type: str = "",
    ) -> Dict[str, AggregateMetrics]:
        """
        Compute metrics separately for each change severity.

        Returns
        -------
        dict
            Mapping from severity ("conflicting", "compatible", "decoy",
            "no_change") to AggregateMetrics.
        """
        by_severity: Dict[str, List[EpisodeRecord]] = {
            "conflicting": [],
            "compatible": [],
            "decoy": [],
            "no_change": [],
        }

        for ep in episodes:
            if not ep.goal_changes:
                by_severity["no_change"].append(ep)
            else:
                # Use the severity of the first goal change
                sev = ep.goal_changes[0].severity
                if sev in by_severity:
                    by_severity[sev].append(ep)

        return {
            sev: MetricsComputer.compute(
                eps,
                termination_strategy=termination_strategy,
                mismatch_type=mismatch_type,
            )
            for sev, eps in by_severity.items()
            if eps
        }
