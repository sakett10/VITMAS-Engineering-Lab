"""Core probability simulations with explicit SeedSequence reproducibility."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from p01_sim.metrics import (
    absolute_error,
    binomial_two_sided_pvalue,
    chi_square_uniformity,
    log_checkpoints,
    proportion_se,
    relative_error,
    theoretical_birthday_curve,
    theoretical_coin_heads,
    theoretical_die_face,
    theoretical_monty_hall,
    theoretical_pi,
    validate_group_range,
    validate_non_negative_int,
    validate_positive_int,
)


def spawn_simulation_rngs(
    seed: int, names: tuple[str, ...]
) -> tuple[dict[str, int], dict[str, np.random.Generator]]:
    """Spawn deterministic child generators and record child seeds via SeedSequence."""
    base_seed = validate_non_negative_int("seed", seed)
    if not names:
        raise ValueError("names must be a non-empty tuple of simulation names")
    parent_seq = np.random.SeedSequence(base_seed)
    children = parent_seq.spawn(len(names))
    child_seeds: dict[str, int] = {}
    rngs: dict[str, np.random.Generator] = {}
    for name, child in zip(names, children, strict=True):
        child_seeds[name] = int(child.generate_state(1, dtype=np.uint64)[0])
        rngs[name] = np.random.default_rng(child)
    return child_seeds, rngs


@dataclass(frozen=True)
class CoinDiceResult:
    """Results for fair coin flip and fair 6-sided die roll simulations."""

    trials: int
    heads_count: int
    tails_count: int
    heads_prob: float
    tails_prob: float
    theoretical_heads: float
    coin_abs_error: float
    coin_se: float
    coin_pvalue: float
    coin_checkpoints: np.ndarray
    coin_running_heads: np.ndarray
    die_sides: int
    die_counts: np.ndarray
    die_probs: np.ndarray
    theoretical_die_prob: float
    die_max_abs_error: float
    die_chi2_stat: float
    die_chi2_pvalue: float

    def to_summary_dict(self) -> dict[str, Any]:
        """Convert summary metrics into JSON-serializable native Python types."""
        return {
            "trials": int(self.trials),
            "coin": {
                "heads_count": int(self.heads_count),
                "tails_count": int(self.tails_count),
                "experimental_heads_prob": float(self.heads_prob),
                "experimental_tails_prob": float(self.tails_prob),
                "theoretical_heads_prob": float(self.theoretical_heads),
                "absolute_error": float(self.coin_abs_error),
                "standard_error": float(self.coin_se),
                "binomial_pvalue": float(self.coin_pvalue),
            },
            "die": {
                "sides": int(self.die_sides),
                "face_counts": {
                    str(face): int(cnt)
                    for face, cnt in enumerate(self.die_counts, start=1)
                },
                "face_probs": {
                    str(face): float(prob)
                    for face, prob in enumerate(self.die_probs, start=1)
                },
                "theoretical_face_prob": float(self.theoretical_die_prob),
                "max_face_abs_error": float(self.die_max_abs_error),
                "chi_square_statistic": float(self.die_chi2_stat),
                "chi_square_pvalue": float(self.die_chi2_pvalue),
            },
        }


def simulate_coin_and_dice(trials: int, rng: np.random.Generator) -> CoinDiceResult:
    """Simulate *trials* fair coin flips and *trials* fair 6-sided die rolls."""
    n_trials = validate_positive_int("trials", trials)
    die_sides = 6

    flips = rng.integers(0, 2, size=n_trials, dtype=np.int8)
    cum_heads = np.cumsum(flips, dtype=np.int64)
    checkpoints = log_checkpoints(n_trials)
    running_heads = cum_heads[checkpoints - 1] / checkpoints

    heads_count = int(cum_heads[-1])
    tails_count = n_trials - heads_count
    heads_prob = heads_count / n_trials
    tails_prob = tails_count / n_trials
    theo_heads = theoretical_coin_heads()

    rolls = rng.integers(1, die_sides + 1, size=n_trials, dtype=np.int8)
    die_counts = np.bincount(rolls, minlength=die_sides + 1)[1:]
    die_probs = die_counts / n_trials
    theo_die = theoretical_die_face(die_sides)
    chi2 = chi_square_uniformity(die_counts)

    return CoinDiceResult(
        trials=n_trials,
        heads_count=heads_count,
        tails_count=tails_count,
        heads_prob=heads_prob,
        tails_prob=tails_prob,
        theoretical_heads=theo_heads,
        coin_abs_error=absolute_error(heads_prob, theo_heads),
        coin_se=proportion_se(theo_heads, n_trials),
        coin_pvalue=binomial_two_sided_pvalue(heads_count, n_trials, theo_heads),
        coin_checkpoints=checkpoints,
        coin_running_heads=running_heads,
        die_sides=die_sides,
        die_counts=die_counts,
        die_probs=die_probs,
        theoretical_die_prob=theo_die,
        die_max_abs_error=float(np.max(np.abs(die_probs - theo_die))),
        die_chi2_stat=chi2["statistic"],
        die_chi2_pvalue=chi2["pvalue"],
    )


@dataclass(frozen=True)
class BirthdayResult:
    """Results for the Birthday Problem across group sizes [min_n, max_n]."""

    trials: int
    min_n: int
    max_n: int
    days: int
    group_sizes: np.ndarray
    experimental_probs: np.ndarray
    theoretical_probs: np.ndarray
    abs_errors: np.ndarray
    max_abs_error: float
    rmse: float
    experimental_threshold_50: int | None
    theoretical_threshold_50: int | None

    def to_summary_dict(self) -> dict[str, Any]:
        """Convert summary metrics into JSON-serializable native Python types."""
        milestones: list[dict[str, Any]] = []
        for target_n in (1, 22, 23, 30, 50, 70, 80):
            if self.min_n <= target_n <= self.max_n:
                idx = target_n - self.min_n
                milestones.append(
                    {
                        "n": int(target_n),
                        "experimental_prob": float(self.experimental_probs[idx]),
                        "theoretical_prob": float(self.theoretical_probs[idx]),
                        "abs_error": float(self.abs_errors[idx]),
                    }
                )
        return {
            "trials_per_group_size": int(self.trials),
            "min_group_size": int(self.min_n),
            "max_group_size": int(self.max_n),
            "days": int(self.days),
            "max_abs_error": float(self.max_abs_error),
            "rmse": float(self.rmse),
            "experimental_first_n_ge_50pct": self.experimental_threshold_50,
            "theoretical_first_n_ge_50pct": self.theoretical_threshold_50,
            "milestones": milestones,
            "group_sizes": [int(v) for v in self.group_sizes],
            "experimental_probs": [float(v) for v in self.experimental_probs],
            "theoretical_probs": [float(v) for v in self.theoretical_probs],
        }


def simulate_birthday_problem(
    trials: int,
    rng: np.random.Generator,
    min_n: int = 1,
    max_n: int = 80,
    days: int = 365,
) -> BirthdayResult:
    """Estimate shared-birthday probabilities for group sizes *min_n*..*max_n*."""
    n_trials = validate_positive_int("trials", trials)
    lo, hi = validate_group_range(min_n, max_n)
    n_days = validate_positive_int("days", days)
    if n_days < 2:
        raise ValueError(f"days must be >= 2, got {n_days}")

    dup_counts = np.zeros(hi, dtype=np.int64)
    batch_size = min(n_trials, 10_000)

    processed = 0
    while processed < n_trials:
        cur_batch = min(batch_size, n_trials - processed)
        birthdays = rng.integers(0, n_days, size=(cur_batch, hi), dtype=np.int16)
        seen = np.zeros((cur_batch, n_days), dtype=bool)
        has_dup = np.zeros(cur_batch, dtype=bool)
        row_idx = np.arange(cur_batch)

        for k in range(hi):
            col = birthdays[:, k]
            already_seen = seen[row_idx, col]
            has_dup |= already_seen
            seen[row_idx, col] = True
            dup_counts[k] += int(np.count_nonzero(has_dup))

        processed += cur_batch

    group_sizes = np.arange(lo, hi + 1, dtype=np.int64)
    exp_probs = dup_counts[lo - 1 : hi] / n_trials
    theo_probs = theoretical_birthday_curve(min_n=lo, max_n=hi, days=n_days)
    abs_errs = np.abs(exp_probs - theo_probs)

    exp_ge_50 = group_sizes[exp_probs >= 0.5]
    theo_ge_50 = group_sizes[theo_probs >= 0.5]

    return BirthdayResult(
        trials=n_trials,
        min_n=lo,
        max_n=hi,
        days=n_days,
        group_sizes=group_sizes,
        experimental_probs=exp_probs,
        theoretical_probs=theo_probs,
        abs_errors=abs_errs,
        max_abs_error=float(np.max(abs_errs)),
        rmse=float(np.sqrt(np.mean(abs_errs**2))),
        experimental_threshold_50=int(exp_ge_50[0]) if exp_ge_50.size > 0 else None,
        theoretical_threshold_50=int(theo_ge_50[0]) if theo_ge_50.size > 0 else None,
    )


@dataclass(frozen=True)
class MonteCarloPiResult:
    """Results for Monte Carlo estimation of pi on [-1, 1]^2."""

    trials: int
    inside_count: int
    pi_estimate: float
    theoretical_pi: float
    abs_error: float
    rel_error: float
    theoretical_se: float
    checkpoints: np.ndarray
    running_pi: np.ndarray
    scatter_x: np.ndarray
    scatter_y: np.ndarray
    scatter_inside: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        """Convert summary metrics into JSON-serializable native Python types."""
        return {
            "trials": int(self.trials),
            "inside_count": int(self.inside_count),
            "inside_fraction": float(self.inside_count / self.trials),
            "experimental_pi": float(self.pi_estimate),
            "theoretical_pi": float(self.theoretical_pi),
            "absolute_error": float(self.abs_error),
            "relative_error": float(self.rel_error),
            "theoretical_standard_error": float(self.theoretical_se),
        }


def simulate_monte_carlo_pi(
    trials: int,
    rng: np.random.Generator,
    scatter_limit: int = 5000,
) -> MonteCarloPiResult:
    """Estimate pi by uniform sampling in [-1, 1]^2 and checking x^2 + y^2 <= 1."""
    n_trials = validate_positive_int("trials", trials)
    s_limit = validate_positive_int("scatter_limit", scatter_limit)

    x = rng.uniform(-1.0, 1.0, size=n_trials)
    y = rng.uniform(-1.0, 1.0, size=n_trials)
    inside = (x * x + y * y) <= 1.0

    cum_inside = np.cumsum(inside, dtype=np.int64)
    checkpoints = log_checkpoints(n_trials)
    running_pi = 4.0 * cum_inside[checkpoints - 1] / checkpoints

    inside_count = int(cum_inside[-1])
    pi_est = 4.0 * inside_count / n_trials
    theo_pi = theoretical_pi()
    p_circle = theo_pi / 4.0
    theo_se = 4.0 * math.sqrt(p_circle * (1.0 - p_circle) / n_trials)
    rel_err = relative_error(pi_est, theo_pi)

    n_scatter = min(n_trials, s_limit)
    return MonteCarloPiResult(
        trials=n_trials,
        inside_count=inside_count,
        pi_estimate=pi_est,
        theoretical_pi=theo_pi,
        abs_error=absolute_error(pi_est, theo_pi),
        rel_error=0.0 if rel_err is None else rel_err,
        theoretical_se=theo_se,
        checkpoints=checkpoints,
        running_pi=running_pi,
        scatter_x=x[:n_scatter],
        scatter_y=y[:n_scatter],
        scatter_inside=inside[:n_scatter],
    )


@dataclass(frozen=True)
class MontyHallResult:
    """Results for Monty Hall stay vs switch strategy simulations."""

    trials: int
    doors: int
    stay_wins: int
    switch_wins: int
    stay_win_rate: float
    switch_win_rate: float
    theoretical_stay: float
    theoretical_switch: float
    stay_abs_error: float
    switch_abs_error: float
    stay_se: float
    switch_se: float
    stay_pvalue: float
    switch_pvalue: float
    switch_advantage: float
    checkpoints: np.ndarray
    running_stay: np.ndarray
    running_switch: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        """Convert summary metrics into JSON-serializable native Python types."""
        return {
            "trials": int(self.trials),
            "doors": int(self.doors),
            "stay": {
                "wins": int(self.stay_wins),
                "experimental_win_rate": float(self.stay_win_rate),
                "theoretical_win_rate": float(self.theoretical_stay),
                "absolute_error": float(self.stay_abs_error),
                "standard_error": float(self.stay_se),
                "binomial_pvalue": float(self.stay_pvalue),
            },
            "switch": {
                "wins": int(self.switch_wins),
                "experimental_win_rate": float(self.switch_win_rate),
                "theoretical_win_rate": float(self.theoretical_switch),
                "absolute_error": float(self.switch_abs_error),
                "standard_error": float(self.switch_se),
                "binomial_pvalue": float(self.switch_pvalue),
            },
            "switch_advantage": float(self.switch_advantage),
        }


def simulate_monty_hall(
    trials: int,
    rng: np.random.Generator,
    doors: int = 3,
) -> MontyHallResult:
    """Simulate *trials* Monty Hall games comparing stay vs switch strategies."""
    n_trials = validate_positive_int("trials", trials)
    n_doors = validate_positive_int("doors", doors)
    if n_doors < 3:
        raise ValueError(f"doors must be >= 3, got {n_doors}")

    prize_doors = rng.integers(0, n_doors, size=n_trials, dtype=np.int16)
    initial_choices = rng.integers(0, n_doors, size=n_trials, dtype=np.int16)

    if n_doors == 3:
        # Host opens the unique goat door when initial != prize, else picks randomly among the 2 goats.
        same = prize_doors == initial_choices
        alt_offset = rng.integers(1, 3, size=n_trials, dtype=np.int16)
        host_when_same = (initial_choices + alt_offset) % 3
        host_when_diff = 3 - prize_doors - initial_choices
        host_opens = np.where(same, host_when_same, host_when_diff)
        switch_choices = 3 - initial_choices - host_opens
    else:
        # Host opens (n_doors - 2) goat doors, leaving initial_choice and 1 other door.
        # If initial != prize, the remaining door is prize_doors; if initial == prize, pick 1 random goat.
        same = prize_doors == initial_choices
        rand_offset = rng.integers(1, n_doors, size=n_trials, dtype=np.int16)
        random_other = (initial_choices + rand_offset) % n_doors
        switch_choices = np.where(same, random_other, prize_doors)

    stay_win_mask = initial_choices == prize_doors
    switch_win_mask = switch_choices == prize_doors

    cum_stay = np.cumsum(stay_win_mask, dtype=np.int64)
    cum_switch = np.cumsum(switch_win_mask, dtype=np.int64)
    checkpoints = log_checkpoints(n_trials)
    running_stay = cum_stay[checkpoints - 1] / checkpoints
    running_switch = cum_switch[checkpoints - 1] / checkpoints

    stay_wins = int(cum_stay[-1])
    switch_wins = int(cum_switch[-1])
    stay_rate = stay_wins / n_trials
    switch_rate = switch_wins / n_trials
    theo = theoretical_monty_hall(n_doors)

    return MontyHallResult(
        trials=n_trials,
        doors=n_doors,
        stay_wins=stay_wins,
        switch_wins=switch_wins,
        stay_win_rate=stay_rate,
        switch_win_rate=switch_rate,
        theoretical_stay=theo["stay"],
        theoretical_switch=theo["switch"],
        stay_abs_error=absolute_error(stay_rate, theo["stay"]),
        switch_abs_error=absolute_error(switch_rate, theo["switch"]),
        stay_se=proportion_se(theo["stay"], n_trials),
        switch_se=proportion_se(theo["switch"], n_trials),
        stay_pvalue=binomial_two_sided_pvalue(stay_wins, n_trials, theo["stay"]),
        switch_pvalue=binomial_two_sided_pvalue(switch_wins, n_trials, theo["switch"]),
        switch_advantage=switch_rate - stay_rate,
        checkpoints=checkpoints,
        running_stay=running_stay,
        running_switch=running_switch,
    )
