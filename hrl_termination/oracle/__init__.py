"""Oracles for ground-truth optimal switching.

``BFSOracle`` counts grid cells and is kept for diagnostics/back-compat;
``run_clairvoyant_oracle`` counts primitive agent actions and is what regret is
measured against.
"""

from hrl_termination.oracle.bfs_oracle import BFSOracle
from hrl_termination.oracle.clairvoyant_oracle import (
    ClairvoyantOracleResult,
    run_clairvoyant_oracle,
)

__all__ = ["BFSOracle", "ClairvoyantOracleResult", "run_clairvoyant_oracle"]
