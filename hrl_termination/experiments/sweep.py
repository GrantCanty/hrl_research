"""
Sweep runner: parallel multi-config experiment execution.

Generates a Cartesian product of parameter values and distributes
experiment configurations across multiple processes.

Reference: Implementation plan — Component 7.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from hrl_termination.experiments.configs import ExperimentConfig, SweepConfig
from hrl_termination.experiments.runner import ExperimentRunner
from hrl_termination.logging.metrics import AggregateMetrics, MetricsComputer


def _run_single_config(config: ExperimentConfig) -> dict:
    """
    Run a single experiment config (target function for process pool).

    Returns the metrics as a dict (must be picklable for multiprocessing).
    """
    runner = ExperimentRunner(config)
    metrics = runner.run()
    return metrics.to_dict()


class SweepRunner:
    """
    Parallel sweep runner.

    Generates all configurations from a SweepConfig, distributes them
    across a process pool, collects results, and aggregates them.

    Parameters
    ----------
    sweep_config : SweepConfig
        Defines the parameter sweep grid.
    max_parallel : int
        Maximum number of configs to run simultaneously.
    """

    def __init__(
        self,
        sweep_config: SweepConfig,
        max_parallel: Optional[int] = None,
    ):
        self.sweep_config = sweep_config
        self.max_parallel = max_parallel or sweep_config.max_parallel_configs
        self.configs: List[ExperimentConfig] = []
        self.results: List[dict] = []

    def run(self) -> List[dict]:
        """
        Generate configs and run all experiments.

        Returns
        -------
        list of dict
            Metrics dictionaries for each config.
        """
        # Generate configs
        self.configs = self.sweep_config.generate_configs()
        n_configs = len(self.configs)
        print(f"Sweep: {n_configs} configurations generated")

        # Create output directory
        output_dir = Path(self.sweep_config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save sweep config
        with open(output_dir / "sweep_config.json", "w") as f:
            json.dump({
                "n_configs": n_configs,
                "strategies": self.sweep_config.termination_strategies,
                "deliberation_costs": self.sweep_config.deliberation_costs,
                "mismatch_types": self.sweep_config.mismatch_types,
                "mismatch_thresholds": self.sweep_config.mismatch_thresholds,
                "severities": self.sweep_config.change_severities,
                "num_episodes_per_config": self.sweep_config.num_episodes,
            }, f, indent=2)

        # Run in parallel
        start_time = time.time()
        self.results = []

        if self.max_parallel <= 1:
            # Sequential execution (useful for debugging)
            for config in tqdm(self.configs, desc="Sweep progress"):
                result = _run_single_config(config)
                self.results.append(result)
        else:
            # Parallel execution
            with ProcessPoolExecutor(max_workers=self.max_parallel) as executor:
                futures = {
                    executor.submit(_run_single_config, config): i
                    for i, config in enumerate(self.configs)
                }

                with tqdm(total=n_configs, desc="Sweep progress") as pbar:
                    for future in as_completed(futures):
                        idx = futures[future]
                        try:
                            result = future.result()
                            self.results.append(result)
                        except Exception as e:
                            print(f"Config {idx} failed: {e}")
                            self.results.append({"error": str(e), "config_idx": idx})
                        pbar.update(1)

        elapsed = time.time() - start_time
        print(f"Sweep completed in {elapsed:.1f}s ({n_configs} configs)")

        # Save aggregated results
        with open(output_dir / "all_results.json", "w") as f:
            json.dump(self.results, f, indent=2)

        return self.results

    def get_results_by_strategy(self) -> dict:
        """
        Group results by termination strategy.

        Returns
        -------
        dict
            Mapping from strategy name → list of metrics dicts.
        """
        by_strategy: dict = {}
        for result in self.results:
            if "error" in result:
                continue
            strategy = result.get("termination_strategy", "unknown")
            by_strategy.setdefault(strategy, []).append(result)
        return by_strategy

    def get_results_by_mismatch(self) -> dict:
        """
        Group results by mismatch detector type.

        Returns
        -------
        dict
            Mapping from mismatch type → list of metrics dicts.
        """
        by_mismatch: dict = {}
        for result in self.results:
            if "error" in result:
                continue
            mismatch = result.get("mismatch_type", "unknown")
            by_mismatch.setdefault(mismatch, []).append(result)
        return by_mismatch
