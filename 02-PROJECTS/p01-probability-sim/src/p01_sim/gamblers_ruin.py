"""Optional Gambler's Ruin random-walk simulation and theoretical comparison."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from p01_sim.metrics import (
    absolute_error,
    proportion_se,
    theoretical_gamblers_ruin,
    validate_non_negative_int,
    validate_positive_int,
    validate_probability,
)


@dataclass(frozen=True)
class GamblersRuinResult:
    """Results for 1D Gambler's Ruin random walk with absorbing barriers."""

    trials: int
    start_wealth: int
    target_wealth: int
    p_win: float
    max_steps: int
    ruin_count: int
    target_count: int
    truncated_count: int
    experimental_ruin_prob: float
    experimental_target_prob: float
    theoretical_ruin_prob: float
    theoretical_target_prob: float
    ruin_abs_error: float
    ruin_se: float
    mean_steps: float
    median_steps: float
    theoretical_expected_steps: float
    steps_abs_error: float
    steps_to_absorption: np.ndarray
    sample_paths: list[np.ndarray]

    def to_summary_dict(self) -> dict[str, Any]:
        """Convert summary metrics into JSON-serializable native Python types."""
        return {
            "trials": int(self.trials),
            "start_wealth": int(self.start_wealth),
            "target_wealth": int(self.target_wealth),
            "p_win": float(self.p_win),
            "max_steps": int(self.max_steps),
            "ruin_count": int(self.ruin_count),
            "target_count": int(self.target_count),
            "truncated_count": int(self.truncated_count),
            "experimental_ruin_prob": float(self.experimental_ruin_prob),
            "experimental_target_prob": float(self.experimental_target_prob),
            "theoretical_ruin_prob": float(self.theoretical_ruin_prob),
            "theoretical_target_prob": float(self.theoretical_target_prob),
            "ruin_abs_error": float(self.ruin_abs_error),
            "ruin_standard_error": float(self.ruin_se),
            "experimental_mean_steps": float(self.mean_steps),
            "experimental_median_steps": float(self.median_steps),
            "theoretical_expected_steps": float(self.theoretical_expected_steps),
            "steps_abs_error": float(self.steps_abs_error),
        }


def simulate_gamblers_ruin(
    trials: int,
    rng: np.random.Generator,
    start_wealth: int = 10,
    target_wealth: int = 20,
    p_win: float = 0.5,
    max_steps: int = 10_000,
    sample_paths: int = 15,
) -> GamblersRuinResult:
    """Simulate *trials* independent 1D Gambler's Ruin trajectories."""
    n_trials = validate_positive_int("trials", trials)
    target = validate_positive_int("target_wealth", target_wealth)
    start = validate_non_negative_int("start_wealth", start_wealth)
    if start > target:
        raise ValueError(
            f"start_wealth ({start}) cannot exceed target_wealth ({target})"
        )
    p = validate_probability("p_win", p_win)
    step_cap = validate_positive_int("max_steps", max_steps)
    n_sample = validate_positive_int("sample_paths", sample_paths)

    theo = theoretical_gamblers_ruin(start, target, p_win=p)

    wealth = np.full(n_trials, start, dtype=np.int32)
    steps = np.zeros(n_trials, dtype=np.int32)
    active = (wealth > 0) & (wealth < target)

    n_tracked = min(n_trials, n_sample)
    tracked_histories: list[list[int]] = [[start] for _ in range(n_tracked)]

    step = 0
    while np.any(active) and step < step_cap:
        step += 1
        active_idx = np.flatnonzero(active)
        wins = rng.random(active_idx.size) < p
        deltas = np.where(wins, 1, -1).astype(np.int32)
        wealth[active_idx] += deltas
        steps[active_idx] = step

        for idx in active_idx:
            if idx < n_tracked:
                tracked_histories[idx].append(int(wealth[idx]))
            else:
                break

        active[active_idx] = (wealth[active_idx] > 0) & (wealth[active_idx] < target)

    ruin_count = int(np.count_nonzero(wealth == 0))
    target_count = int(np.count_nonzero(wealth == target))
    truncated_count = int(np.count_nonzero(active))

    exp_ruin = ruin_count / n_trials
    exp_target = target_count / n_trials
    mean_steps = float(np.mean(steps))
    median_steps = float(np.median(steps))

    sample_arrays = [np.asarray(hist, dtype=np.int32) for hist in tracked_histories]

    return GamblersRuinResult(
        trials=n_trials,
        start_wealth=start,
        target_wealth=target,
        p_win=p,
        max_steps=step_cap,
        ruin_count=ruin_count,
        target_count=target_count,
        truncated_count=truncated_count,
        experimental_ruin_prob=exp_ruin,
        experimental_target_prob=exp_target,
        theoretical_ruin_prob=theo["p_ruin"],
        theoretical_target_prob=theo["p_target"],
        ruin_abs_error=absolute_error(exp_ruin, theo["p_ruin"]),
        ruin_se=proportion_se(theo["p_ruin"], n_trials),
        mean_steps=mean_steps,
        median_steps=median_steps,
        theoretical_expected_steps=theo["expected_steps"],
        steps_abs_error=absolute_error(mean_steps, theo["expected_steps"]),
        steps_to_absorption=steps,
        sample_paths=sample_arrays,
    )
