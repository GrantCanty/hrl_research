"""
Statistical Change-Point / CUSUM Mismatch Detector.

Implements sequential Cumulative Sum (CUSUM) change-point detection
from canonical non-stationary reinforcement learning and sequential analysis.

Tracks the cumulative accumulation of observation discrepancy:
    S_t = max(0, S_{t-1} + e_t - ν)
where e_t is the instantaneous goal/transition error, ν is a drift/slack
parameter that prevents drift under noise, and the normalized signal is:
    M(s, o, g) = min(1.0, S_t / H)

Reference:
- Page, E. S. (1954). Continuous inspection schemes. Biometrika, 41(1/2), 100-115.
- Basseville, M., & Nikiforov, I. V. (1993). Detection of Abrupt Changes: Theory and Application.
- hrl_report.tex Section 9.1 — Student 1: Goal-Aware Option Monitoring.
"""

from __future__ import annotations

from typing import Optional

from hrl_termination.mismatch.base_mismatch import MismatchDetector
from hrl_termination.mismatch.multi_item import unfulfilled_objective
from hrl_termination.options.base_option import Option


class CUSUMChangeDetector(MismatchDetector):
    """
    Cumulative Sum (CUSUM) change-point mismatch detector.

    Accumulates evidence of an objective shift over time. Gracefully decays
    back to 0 if an announcement reverts (as in decoy shifts) or if the
    agent aligns with the goal.
    """

    def __init__(self, drift: float = 0.1, horizon: float = 2.0) -> None:
        """
        Parameters
        ----------
        drift : float
            Allowable drift / slack parameter ν. Subtracts from accumulation
            each step to suppress transient noise.
        horizon : float
            Decision horizon scale H for normalization to [0, 1].
        """
        self.drift = drift
        self.horizon = max(0.1, horizon)
        self._accumulator: float = 0.0
        self._last_option_target: Optional[str] = None

    @property
    def name(self) -> str:
        return "cusum"

    def reset(self) -> None:
        """Reset the internal accumulator."""
        self._accumulator = 0.0
        self._last_option_target = None

    def compute(
        self,
        state: dict,
        active_option: Option,
        current_goal: str,
    ) -> float:
        """
        Compute normalized CUSUM mismatch score M(s, o, g) ∈ [0, 1].
        """
        target = getattr(active_option, "target_goal", None)

        # Reset accumulator on option boundary
        if target != self._last_option_target:
            self._accumulator = 0.0
            self._last_option_target = target

        # Determine instantaneous error e_t ∈ [0, 1]
        unfulfilled = unfulfilled_objective(state)
        if unfulfilled is not None:
            # Multi-item: instantaneous error is 0 if active option serves any unfulfilled item
            e_t = 0.0 if target in unfulfilled else 1.0
        else:
            # Single-goal: instantaneous error is 0 if target matches current goal
            e_t = 0.0 if target == current_goal else 1.0

        # CUSUM recursion: S_t = max(0, S_{t-1} + e_t - ν)
        self._accumulator = max(0.0, self._accumulator + e_t - self.drift)
        # Cap at horizon so recovery/decay starts immediately upon goal reversion
        self._accumulator = min(self.horizon, self._accumulator)

        # Normalize to [0, 1]
        score = self._accumulator / self.horizon
        return float(score)
