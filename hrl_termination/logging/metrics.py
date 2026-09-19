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
    # Detection rate: fraction of episodes whose change actually invalidated the
    # running option in which M crossed τ after t* while it was invalidated.
    # Positives are defined by option validity, not by the generator's severity
    # name: a "conflicting" change can leave the option valid and a
    # "compatible" one can remove the pursued goal.
    detection_rate: float = 0.0
    # Detection FP: episodes whose change did NOT invalidate the option in which
    # M nonetheless crossed τ after t* while the option was still valid.
    detection_false_positive_rate: float = 0.0
    # Decision FP: the same for β actually firing a switch.
    decision_false_positive_rate: float = 0.0
    # Backwards-compatible alias of the decision rate (its original meaning).
    false_positive_rate: float = 0.0
    # The superseded severity-name accounting, kept so the two views can be
    # compared: positives are conflicting episodes, negatives decoy/compatible.
    detection_rate_by_severity: float = 0.0
    detection_false_positive_rate_by_severity: float = 0.0
    decision_false_positive_rate_by_severity: float = 0.0
    # Denominators behind the two views.
    num_invalidating_episodes: int = 0
    num_non_invalidating_episodes: int = 0
    num_benign_episodes: int = 0
    num_conflicting_episodes: int = 0
    # How often the severity name and the option's actual fate disagreed.
    num_conflicting_not_invalidating: int = 0
    num_compatible_invalidating: int = 0
    num_decoy_announced_invalidating: int = 0
    wasted_steps_mean: float = 0.0
    wasted_steps_std: float = 0.0
    oracle_steps_after_change_mean: float = 0.0
    wasted_steps_ratio: float = 0.0
    decoy_window_suppression_rate: float = 0.0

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
    regret_eligible_episodes: int = 0
    regret_excluded_episodes: int = 0
    deliberation_cost_mean: float = 0.0
    deliberation_cost_std: float = 0.0
    macro_duration_mean: float = 0.0
    macro_duration_std: float = 0.0
    macro_duration_p50: float = 0.0
    macro_duration_p95: float = 0.0
    normalized_regret_mean: float = 0.0
    normalized_regret_std: float = 0.0
    deliberation_breakeven_zeta: Optional[float] = None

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
            "detection_rate_by_severity": self.detection_rate_by_severity,
            "detection_false_positive_rate_by_severity":
                self.detection_false_positive_rate_by_severity,
            "decision_false_positive_rate_by_severity":
                self.decision_false_positive_rate_by_severity,
            "num_invalidating_episodes": self.num_invalidating_episodes,
            "num_non_invalidating_episodes": self.num_non_invalidating_episodes,
            "num_benign_episodes": self.num_benign_episodes,
            "num_conflicting_episodes": self.num_conflicting_episodes,
            "num_conflicting_not_invalidating": self.num_conflicting_not_invalidating,
            "num_compatible_invalidating": self.num_compatible_invalidating,
            "num_decoy_announced_invalidating": self.num_decoy_announced_invalidating,
            "label_definition": (
                "positives are episodes whose change invalidated the running "
                "option against the true objective; the severity-name view is "
                "reported under *_by_severity"
            ),
            "wasted_steps_mean": self.wasted_steps_mean,
            "wasted_steps_std": self.wasted_steps_std,
            "oracle_steps_after_change_mean": self.oracle_steps_after_change_mean,
            "wasted_steps_ratio": self.wasted_steps_ratio,
            "decoy_window_suppression_rate": self.decoy_window_suppression_rate,
            "switching_frequency_mean": self.switching_frequency_mean,
            "switching_frequency_std": self.switching_frequency_std,
            "strategy_switching_frequency_mean": self.strategy_switching_frequency_mean,
            "strategy_switching_frequency_std": self.strategy_switching_frequency_std,
            "episodic_return_mean": self.episodic_return_mean,
            "episodic_return_std": self.episodic_return_std,
            "success_rate": self.success_rate,
            "regret_mean": self.regret_mean,
            "regret_std": self.regret_std,
            "regret_eligible_episodes": self.regret_eligible_episodes,
            "regret_excluded_episodes": self.regret_excluded_episodes,
            "deliberation_cost_mean": self.deliberation_cost_mean,
            "deliberation_cost_std": self.deliberation_cost_std,
            "macro_duration_mean": self.macro_duration_mean,
            "macro_duration_std": self.macro_duration_std,
            "macro_duration_p50": self.macro_duration_p50,
            "macro_duration_p95": self.macro_duration_p95,
            "normalized_regret_mean": self.normalized_regret_mean,
            "normalized_regret_std": self.normalized_regret_std,
            "deliberation_breakeven_zeta": self.deliberation_breakeven_zeta,
            "num_episodes": self.num_episodes,
            "termination_strategy": self.termination_strategy,
            "mismatch_type": self.mismatch_type,
        }


class MetricsComputer:
    """
    Computes aggregate metrics from a list of episode records.

    Detection and decision positives are the changes that actually invalidated
    the running option against the objective that earns reward; every other
    change is a negative, so firing on one is a false positive.  The older
    severity-name accounting (conflicting = positive, compatible/decoy =
    negative) is reported alongside under ``*_by_severity``, and
    :meth:`compute_by_severity` still slices episodes by severity name.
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

        # Detection delay, measured on the crossings that happened while the
        # option really was invalidated (falling back to the plain post-change
        # crossing for records written before that field existed).
        delays = [
            d for d in (
                getattr(ep, "detection_delay_invalidated", None)
                if getattr(ep, "option_invalidated_true", False)
                else None
                for ep in episodes
            ) if d is not None
        ]
        if not delays:
            delays = [
                ep.detection_delay for ep in episodes
                if ep.detection_delay is not None
            ]
        delay_mean = float(np.mean(delays)) if delays else 0.0
        delay_std = float(np.std(delays)) if delays else 0.0

        changed = [ep for ep in episodes if ep.goal_changes]

        def _severity(ep: EpisodeRecord) -> Optional[str]:
            return ep.goal_changes[0].severity if ep.goal_changes else None

        def _invalidated(ep: EpisodeRecord) -> bool:
            return bool(getattr(ep, "option_invalidated_true", False))

        # Primary accounting: positives are the changes that actually took the
        # running option's target off the true objective, whatever the
        # generator called the severity.
        invalidating = [ep for ep in changed if _invalidated(ep)]
        non_invalidating = [ep for ep in changed if not _invalidated(ep)]

        detection_rate = (
            sum(
                1 for ep in invalidating
                if getattr(ep, "detection_delay_invalidated", None) is not None
            ) / len(invalidating)
            if invalidating else 0.0
        )
        detection_fp_rate = (
            sum(
                1 for ep in non_invalidating
                if getattr(ep, "detection_while_valid", False)
            ) / len(non_invalidating)
            if non_invalidating else 0.0
        )
        decision_fp_rate = (
            sum(
                1 for ep in non_invalidating
                if getattr(ep, "decision_while_valid", False)
            ) / len(non_invalidating)
            if non_invalidating else 0.0
        )

        # Secondary accounting: the severity-name rule the metrics used before.
        detection_rate_sev = (
            sum(1 for ep in changed if ep.detection_delay is not None) / len(changed)
            if changed else 0.0
        )
        decoy_compatible = [
            ep for ep in episodes
            if any(gc.severity in ("decoy", "compatible")
                   for gc in ep.goal_changes)
        ]
        conflicting_eps = [ep for ep in changed if _severity(ep) == "conflicting"]
        if decoy_compatible:
            detection_fp_rate_sev = sum(
                1 for ep in decoy_compatible
                if ep.detection_delay is not None
            ) / len(decoy_compatible)
            decision_fp_rate_sev = sum(
                1 for ep in decoy_compatible
                if any(
                    (sw.get("reason") if isinstance(sw, dict) else getattr(sw, "reason", "")) == "termination_strategy"
                    for sw in ep.option_switches
                )
            ) / len(decoy_compatible)
        else:
            detection_fp_rate_sev = 0.0
            decision_fp_rate_sev = 0.0

        decoy_eps = [ep for ep in changed if _severity(ep) == "decoy"]
        if decoy_eps:
            decoy_suppression_rate = sum(
                1 for ep in decoy_eps
                if ep.detection_delay is None
            ) / len(decoy_eps)
        else:
            decoy_suppression_rate = 1.0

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
        regrets = [ep.regret for ep in episodes if ep.regret is not None]
        regret_mean = float(np.mean(regrets)) if regrets else 0.0
        regret_std = float(np.std(regrets)) if regrets else 0.0

        # Deliberation cost
        delib_costs = [ep.deliberation_cost_paid for ep in episodes]
        delib_mean = float(np.mean(delib_costs))
        delib_std = float(np.std(delib_costs))

        # Macro-durations (k)
        all_durations = [
            d for ep in episodes for d in getattr(ep, "macro_durations", [])
        ]
        macro_duration_mean = float(np.mean(all_durations)) if all_durations else 0.0
        macro_duration_std = float(np.std(all_durations)) if all_durations else 0.0
        macro_duration_p50 = float(np.median(all_durations)) if all_durations else 0.0
        macro_duration_p95 = float(np.percentile(all_durations, 95)) if all_durations else 0.0

        # Normalized regret: (agent_steps - oracle_steps) / oracle_steps
        norm_regrets = [
            (ep.regret / ep.oracle_steps)
            for ep in episodes
            if ep.regret is not None and getattr(ep, "oracle_steps", 0) > 0
        ]
        norm_regret_mean = float(np.mean(norm_regrets)) if norm_regrets else 0.0
        norm_regret_std = float(np.std(norm_regrets)) if norm_regrets else 0.0

        # Deliberation break-even zeta: crossover where switching cost equals wasted steps saved
        delib_breakeven_zeta = (
            float(wasted_mean / strategy_switch_mean)
            if strategy_switch_mean > 0.01 and wasted_mean > 0
            else None
        )

        return AggregateMetrics(
            detection_delay_mean=delay_mean,
            detection_delay_std=delay_std,
            detection_rate=detection_rate,
            detection_false_positive_rate=detection_fp_rate,
            decision_false_positive_rate=decision_fp_rate,
            false_positive_rate=decision_fp_rate,
            detection_rate_by_severity=detection_rate_sev,
            detection_false_positive_rate_by_severity=detection_fp_rate_sev,
            decision_false_positive_rate_by_severity=decision_fp_rate_sev,
            num_invalidating_episodes=len(invalidating),
            num_non_invalidating_episodes=len(non_invalidating),
            num_benign_episodes=len(decoy_compatible),
            num_conflicting_episodes=len(conflicting_eps),
            num_conflicting_not_invalidating=sum(
                1 for ep in conflicting_eps if not _invalidated(ep)
            ),
            num_compatible_invalidating=sum(
                1 for ep in changed
                if _severity(ep) == "compatible" and _invalidated(ep)
            ),
            num_decoy_announced_invalidating=sum(
                1 for ep in changed
                if _severity(ep) == "decoy"
                and getattr(ep, "option_invalidated_announced", False)
            ),
            wasted_steps_mean=wasted_mean,
            wasted_steps_std=wasted_std,
            oracle_steps_after_change_mean=oracle_after_mean,
            wasted_steps_ratio=wasted_ratio,
            decoy_window_suppression_rate=decoy_suppression_rate,
            switching_frequency_mean=switch_mean,
            switching_frequency_std=switch_std,
            strategy_switching_frequency_mean=strategy_switch_mean,
            strategy_switching_frequency_std=strategy_switch_std,
            episodic_return_mean=return_mean,
            episodic_return_std=return_std,
            success_rate=success_rate,
            regret_mean=regret_mean,
            regret_std=regret_std,
            regret_eligible_episodes=len(regrets),
            regret_excluded_episodes=n - len(regrets),
            deliberation_cost_mean=delib_mean,
            deliberation_cost_std=delib_std,
            macro_duration_mean=macro_duration_mean,
            macro_duration_std=macro_duration_std,
            macro_duration_p50=macro_duration_p50,
            macro_duration_p95=macro_duration_p95,
            normalized_regret_mean=norm_regret_mean,
            normalized_regret_std=norm_regret_std,
            deliberation_breakeven_zeta=delib_breakeven_zeta,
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
