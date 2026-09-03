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
    false_positive_rate: float = 0.0
    wasted_steps_mean: float = 0.0
    wasted_steps_std: float = 0.0

    # Student 2 metrics
    switching_frequency_mean: float = 0.0
    switching_frequency_std: float = 0.0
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
            "false_positive_rate": self.false_positive_rate,
            "wasted_steps_mean": self.wasted_steps_mean,
            "wasted_steps_std": self.wasted_steps_std,
            "switching_frequency_mean": self.switching_frequency_mean,
            "switching_frequency_std": self.switching_frequency_std,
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

        # False positive rate: fraction of decoy/compatible episodes where
        # a termination strategy triggered an early switch (unnecessary interruption)
        decoy_compatible = [
            ep for ep in episodes
            if any(gc.severity in ("decoy", "compatible")
                   for gc in ep.goal_changes)
        ]
        if decoy_compatible:
            false_positives = sum(
                1 for ep in decoy_compatible
                if any(
                    (sw.get("reason") if isinstance(sw, dict) else getattr(sw, "reason", "")) == "termination_strategy"
                    for sw in ep.option_switches
                )
            )
            fp_rate = false_positives / len(decoy_compatible)
        else:
            fp_rate = 0.0

        # Wasted steps
        wasted = [ep.wasted_steps for ep in episodes]
        wasted_mean = float(np.mean(wasted))
        wasted_std = float(np.std(wasted))

        # Switching frequency
        switches = [len(ep.option_switches) for ep in episodes]
        switch_mean = float(np.mean(switches))
        switch_std = float(np.std(switches))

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
            false_positive_rate=fp_rate,
            wasted_steps_mean=wasted_mean,
            wasted_steps_std=wasted_std,
            switching_frequency_mean=switch_mean,
            switching_frequency_std=switch_std,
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
            sev: MetricsComputer.compute(eps)
            for sev, eps in by_severity.items()
            if eps
        }
