"""Validation helpers, exact theoretical formulas, and statistical diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats


def validate_positive_int(name: str, value: Any) -> int:
    """Validate that *value* is an integer >= 1 (explicitly rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    int_val = int(value)
    if int_val < 1:
        raise ValueError(f"{name} must be >= 1, got {int_val}")
    return int_val


def validate_non_negative_int(name: str, value: Any) -> int:
    """Validate that *value* is an integer >= 0 (explicitly rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    int_val = int(value)
    if int_val < 0:
        raise ValueError(f"{name} must be >= 0, got {int_val}")
    return int_val


def validate_probability(name: str, value: Any) -> float:
    """Validate that *value* is a finite float in [0.0, 1.0] (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {value!r}")
    prob = float(value)
    if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {prob}")
    return prob


def validate_group_range(min_n: int, max_n: int) -> tuple[int, int]:
    """Validate an inclusive group-size range [min_n, max_n] with min_n >= 1."""
    lo = validate_positive_int("min_n", min_n)
    hi = validate_positive_int("max_n", max_n)
    if lo > hi:
        raise ValueError(f"min_n ({lo}) cannot exceed max_n ({hi})")
    return lo, hi


def theoretical_coin_heads() -> float:
    """Exact theoretical probability of heads for a fair coin."""
    return 0.5


def theoretical_die_face(sides: int = 6) -> float:
    """Exact theoretical probability of any single face on a fair *sides*-sided die."""
    n_sides = validate_positive_int("sides", sides)
    if n_sides < 2:
        raise ValueError(f"sides must be >= 2, got {n_sides}")
    return 1.0 / n_sides


def theoretical_birthday_prob(n: int, days: int = 365) -> float:
    """Exact probability that >= 2 people in a group of *n* share a birthday."""
    group_size = validate_positive_int("n", n)
    n_days = validate_positive_int("days", days)
    if n_days < 2:
        raise ValueError(f"days must be >= 2, got {n_days}")
    if group_size > n_days:
        return 1.0
    no_match_prob = math.prod((n_days - k) / n_days for k in range(group_size))
    return 1.0 - no_match_prob


def theoretical_birthday_curve(
    min_n: int = 1, max_n: int = 80, days: int = 365
) -> np.ndarray:
    """Vector of exact birthday collision probabilities for group sizes [min_n, max_n]."""
    lo, hi = validate_group_range(min_n, max_n)
    n_days = validate_positive_int("days", days)
    if n_days < 2:
        raise ValueError(f"days must be >= 2, got {n_days}")
    return np.array(
        [theoretical_birthday_prob(n, days=n_days) for n in range(lo, hi + 1)],
        dtype=np.float64,
    )


def theoretical_pi() -> float:
    """Exact value of pi."""
    return math.pi


def theoretical_monty_hall(doors: int = 3) -> dict[str, float]:
    """Exact Monty Hall win probabilities for stay vs switch strategies."""
    n_doors = validate_positive_int("doors", doors)
    if n_doors < 3:
        raise ValueError(f"doors must be >= 3, got {n_doors}")
    return {
        "stay": 1.0 / n_doors,
        "switch": (n_doors - 1.0) / n_doors,
    }


def theoretical_gamblers_ruin(
    start_wealth: int, target_wealth: int, p_win: float = 0.5
) -> dict[str, float]:
    """Exact absorption probabilities and expected steps for 1D Gambler's Ruin."""
    target = validate_positive_int("target_wealth", target_wealth)
    start = validate_non_negative_int("start_wealth", start_wealth)
    if start > target:
        raise ValueError(
            f"start_wealth ({start}) cannot exceed target_wealth ({target})"
        )
    p = validate_probability("p_win", p_win)
    q = 1.0 - p

    if start == 0:
        return {"p_ruin": 1.0, "p_target": 0.0, "expected_steps": 0.0}
    if start == target:
        return {"p_ruin": 0.0, "p_target": 1.0, "expected_steps": 0.0}
    if p == 0.0:
        return {"p_ruin": 1.0, "p_target": 0.0, "expected_steps": float(start)}
    if p == 1.0:
        return {"p_ruin": 0.0, "p_target": 1.0, "expected_steps": float(target - start)}

    if math.isclose(p, 0.5, rel_tol=0.0, abs_tol=1e-12):
        p_target = start / target
        p_ruin = (target - start) / target
        expected_steps = float(start * (target - start))
        return {
            "p_ruin": p_ruin,
            "p_target": p_target,
            "expected_steps": expected_steps,
        }

    r = q / p
    if r < 1.0:
        p_target = (1.0 - r**start) / (1.0 - r**target)
    else:
        # Use negative powers to prevent float overflow when r > 1 and target is large.
        inv_r = p / q
        p_target = (inv_r ** (target - start) - inv_r**target) / (1.0 - inv_r**target)

    p_ruin = 1.0 - p_target
    expected_steps = (start - target * p_target) / (q - p)
    return {
        "p_ruin": float(p_ruin),
        "p_target": float(p_target),
        "expected_steps": float(expected_steps),
    }


def absolute_error(experimental: float, theoretical: float) -> float:
    """Absolute difference |experimental - theoretical|."""
    return abs(float(experimental) - float(theoretical))


def relative_error(experimental: float, theoretical: float) -> float | None:
    """Relative error |experimental - theoretical| / |theoretical|, or None if 0."""
    denom = abs(float(theoretical))
    if denom == 0.0:
        return None
    return abs(float(experimental) - float(theoretical)) / denom


def proportion_se(p: float, n: int) -> float:
    """Binomial standard error sqrt(p * (1 - p) / n)."""
    prob = validate_probability("p", p)
    trials = validate_positive_int("n", n)
    return math.sqrt(prob * (1.0 - prob) / trials)


def chi_square_uniformity(counts: np.ndarray) -> dict[str, float]:
    """Chi-square goodness-of-fit test against a discrete uniform distribution."""
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("counts must be a 1D array with at least 2 categories")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("counts sum must be positive")
    expected = np.full_like(arr, total / arr.size)
    stat, pvalue = stats.chisquare(arr, f_exp=expected)
    return {
        "statistic": float(stat),
        "pvalue": float(pvalue),
    }


def binomial_two_sided_pvalue(successes: int, trials: int, p: float) -> float:
    """Exact two-sided binomial test p-value."""
    n_trials = validate_positive_int("trials", trials)
    n_success = validate_non_negative_int("successes", successes)
    if n_success > n_trials:
        raise ValueError(f"successes ({n_success}) cannot exceed trials ({n_trials})")
    prob = validate_probability("p", p)
    res = stats.binomtest(n_success, n_trials, p=prob, alternative="two-sided")
    return float(res.pvalue)


def log_checkpoints(n: int, max_points: int = 400) -> np.ndarray:
    """Sorted unique 1-based checkpoint indices in [1, n] spaced logarithmically."""
    total = validate_positive_int("n", n)
    limit = validate_positive_int("max_points", max_points)
    if total <= limit:
        return np.arange(1, total + 1, dtype=np.int64)
    raw = np.geomspace(1, total, num=limit)
    pts = np.unique(np.clip(np.rint(raw).astype(np.int64), 1, total))
    if pts[0] != 1:
        pts = np.insert(pts, 0, 1)
    if pts[-1] != total:
        pts = np.append(pts, total)
    return pts
