"""Oracles for ground-truth optimal switching.

``BFSOracle`` counts grid cells and is kept for diagnostics/back-compat;
``run_clairvoyant_oracle`` counts primitive agent actions and is what regret is
measured against.  ``plan_collect_all`` is the set-valued counterpart: it plans
an entire multi-item order optimally instead of chaining nearest-item legs.
"""

from hrl_termination.oracle.bfs_oracle import BFSOracle
from hrl_termination.oracle.clairvoyant_oracle import (
    ClairvoyantOracleResult,
    run_clairvoyant_oracle,
)
from hrl_termination.oracle.multi_item_oracle import (
    exact_collection_distance,
    item_in_front,
    plan_collect_all,
    plan_collect_all_with_release,
)

__all__ = [
    "BFSOracle",
    "ClairvoyantOracleResult",
    "run_clairvoyant_oracle",
    "exact_collection_distance",
    "item_in_front",
    "plan_collect_all",
    "plan_collect_all_with_release",
]
