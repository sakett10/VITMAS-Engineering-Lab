"""Unit and integration tests for P01 Probability Simulation Laboratory."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from p01_sim.cli import main, run_all
from p01_sim.gamblers_ruin import simulate_gamblers_ruin
from p01_sim.metrics import (
    theoretical_birthday_curve,
    theoretical_birthday_prob,
    theoretical_coin_heads,
    theoretical_die_face,
    theoretical_gamblers_ruin,
    theoretical_monty_hall,
    theoretical_pi,
)
from p01_sim.simulations import (
    simulate_birthday_problem,
    simulate_coin_and_dice,
    simulate_monte_carlo_pi,
    simulate_monty_hall,
    spawn_simulation_rngs,
)


def test_determinism_identical_and_distinct_seeds(tmp_path: Path) -> None:
    """Identical seeds yield identical summaries; different seeds yield different draws."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_c = tmp_path / "run_c"

    sum_a = run_all(trials=1500, seed=42, output_dir=dir_a)
    sum_b = run_all(trials=1500, seed=42, output_dir=dir_b)
    sum_c = run_all(trials=1500, seed=99, output_dir=dir_c)

    assert sum_a["metadata"]["child_seeds"] == sum_b["metadata"]["child_seeds"]
    assert sum_a["coin_dice"] == sum_b["coin_dice"]
    assert sum_a["birthday"] == sum_b["birthday"]
    assert sum_a["monte_carlo_pi"] == sum_b["monte_carlo_pi"]
    assert sum_a["monty_hall"] == sum_b["monty_hall"]
    assert sum_a["gamblers_ruin"] == sum_b["gamblers_ruin"]

    assert sum_a["metadata"]["child_seeds"] != sum_c["metadata"]["child_seeds"]
    assert (
        sum_a["monte_carlo_pi"]["experimental_pi"]
        != sum_c["monte_carlo_pi"]["experimental_pi"]
    )


def test_exact_theoretical_formulas() -> None:
    """Verify exact theoretical formulas across all simulations."""
    assert theoretical_coin_heads() == 0.5
    assert math.isclose(theoretical_die_face(6), 1.0 / 6.0, rel_tol=0.0, abs_tol=1e-15)
    assert theoretical_pi() == math.pi

    mh3 = theoretical_monty_hall(3)
    assert math.isclose(mh3["stay"], 1.0 / 3.0, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(mh3["switch"], 2.0 / 3.0, rel_tol=0.0, abs_tol=1e-15)

    assert theoretical_birthday_prob(1) == 0.0
    assert math.isclose(theoretical_birthday_prob(2), 1.0 / 365.0, abs_tol=1e-15)
    assert math.isclose(theoretical_birthday_prob(23), 0.5072972343239854, abs_tol=1e-12)
    assert math.isclose(theoretical_birthday_prob(80), 0.9999143319493135, abs_tol=1e-12)
    assert theoretical_birthday_prob(366) == 1.0

    curve = theoretical_birthday_curve(1, 80, 365)
    assert curve.shape == (80,)
    assert np.all(np.diff(curve) > 0.0)

    fair_gr = theoretical_gamblers_ruin(10, 20, p_win=0.5)
    assert math.isclose(fair_gr["p_ruin"], 0.5, abs_tol=1e-12)
    assert math.isclose(fair_gr["p_target"], 0.5, abs_tol=1e-12)
    assert math.isclose(fair_gr["expected_steps"], 100.0, abs_tol=1e-12)

    biased_gr = theoretical_gamblers_ruin(10, 20, p_win=0.45)
    assert 0.5 < biased_gr["p_ruin"] < 1.0
    assert math.isclose(biased_gr["p_ruin"] + biased_gr["p_target"], 1.0, abs_tol=1e-12)

    assert theoretical_gamblers_ruin(0, 20, 0.5)["p_ruin"] == 1.0
    assert theoretical_gamblers_ruin(20, 20, 0.5)["p_target"] == 1.0


def test_birthday_lengths_bounds_and_accuracy() -> None:
    """Birthday simulation covers 1..80 inclusive with probabilities in [0, 1]."""
    _, rngs = spawn_simulation_rngs(42, ("birthday",))
    res = simulate_birthday_problem(10_000, rngs["birthday"], min_n=1, max_n=80, days=365)

    assert res.group_sizes.tolist() == list(range(1, 81))
    assert res.experimental_probs.shape == (80,)
    assert res.theoretical_probs.shape == (80,)
    assert np.all((res.experimental_probs >= 0.0) & (res.experimental_probs <= 1.0))
    assert np.all((res.theoretical_probs >= 0.0) & (res.theoretical_probs <= 1.0))
    assert res.experimental_probs[0] == 0.0
    assert res.theoretical_threshold_50 == 23
    assert res.max_abs_error < 0.03


def test_monty_hall_win_rate_bounds_and_complement() -> None:
    """Monty Hall stay + switch wins equal trials for 3 doors and match 1/3 vs 2/3."""
    _, rngs = spawn_simulation_rngs(42, ("monty_hall",))
    res = simulate_monty_hall(20_000, rngs["monty_hall"], doors=3)

    assert res.stay_wins + res.switch_wins == res.trials
    assert math.isclose(res.stay_win_rate, 1.0 / 3.0, abs_tol=0.02)
    assert math.isclose(res.switch_win_rate, 2.0 / 3.0, abs_tol=0.02)
    assert res.switch_win_rate > res.stay_win_rate


def test_coin_dice_and_pi_convergence_bounds() -> None:
    """Coin, die, and Monte Carlo pi estimates match theory within statistical bounds."""
    _, rngs = spawn_simulation_rngs(42, ("coin_dice", "monte_carlo_pi"))
    cd = simulate_coin_and_dice(20_000, rngs["coin_dice"])
    pi_res = simulate_monte_carlo_pi(20_000, rngs["monte_carlo_pi"])

    assert cd.heads_count + cd.tails_count == cd.trials
    assert int(np.sum(cd.die_counts)) == cd.trials
    assert math.isclose(float(np.sum(cd.die_probs)), 1.0, abs_tol=1e-12)
    assert cd.coin_abs_error < 0.02
    assert cd.die_max_abs_error < 0.02
    assert pi_res.abs_error < 0.05


@pytest.mark.parametrize("p_win", [0.5, 0.45])
def test_gamblers_ruin_matches_theory(p_win: float) -> None:
    """Gambler's Ruin empirical ruin probability and mean steps match theory."""
    _, rngs = spawn_simulation_rngs(42, ("gamblers_ruin",))
    res = simulate_gamblers_ruin(
        5_000,
        rngs["gamblers_ruin"],
        start_wealth=10,
        target_wealth=20,
        p_win=p_win,
        max_steps=10_000,
    )
    assert res.ruin_count + res.target_count + res.truncated_count == res.trials
    assert res.truncated_count == 0
    assert res.ruin_abs_error < 0.03
    assert res.steps_abs_error < 6.0


@pytest.mark.parametrize(
    "fn_call",
    [
        lambda rng: simulate_coin_and_dice(0, rng),
        lambda rng: simulate_coin_and_dice(-5, rng),
        lambda rng: simulate_coin_and_dice(True, rng),  # type: ignore[arg-type]
        lambda rng: simulate_birthday_problem(100, rng, min_n=0, max_n=80),
        lambda rng: simulate_birthday_problem(100, rng, min_n=20, max_n=10),
        lambda rng: simulate_birthday_problem(100, rng, min_n=1, max_n=80, days=1),
        lambda rng: simulate_monte_carlo_pi(0, rng),
        lambda rng: simulate_monty_hall(100, rng, doors=2),
        lambda rng: simulate_gamblers_ruin(100, rng, start_wealth=25, target_wealth=20),
        lambda rng: simulate_gamblers_ruin(100, rng, target_wealth=0),
        lambda rng: simulate_gamblers_ruin(100, rng, p_win=-0.1),
        lambda rng: simulate_gamblers_ruin(100, rng, p_win=1.1),
        lambda rng: simulate_gamblers_ruin(100, rng, max_steps=0),
    ],
)
def test_invalid_inputs_raise_value_error(fn_call) -> None:
    """Invalid parameters raise ValueError instead of silently coercing."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        fn_call(rng)


def test_cli_output_file_creation(tmp_path: Path) -> None:
    """CLI creates valid summary.json and non-empty PNG plots."""
    out_all = tmp_path / "all_outputs"
    exit_code = main(
        ["--trials", "1000", "--seed", "42", "--output-dir", str(out_all)]
    )
    assert exit_code == 0

    summary_file = out_all / "summary.json"
    assert summary_file.is_file()
    payload = json.loads(summary_file.read_text(encoding="utf-8"))

    expected_plots = [
        "coin_dice_convergence.png",
        "birthday_paradox.png",
        "monte_carlo_pi.png",
        "monty_hall.png",
        "gamblers_ruin.png",
    ]
    assert payload["metadata"]["generated_plots"] == expected_plots
    assert len(payload["birthday"]["group_sizes"]) == 80
    assert "gamblers_ruin" in payload

    for plot_name in expected_plots:
        plot_path = out_all / plot_name
        assert plot_path.is_file()
        data = plot_path.read_bytes()
        assert len(data) > 1000
        assert data[:8] == b"\x89PNG\r\n\x1a\n"

    out_core = tmp_path / "core_only"
    exit_core = main(
        [
            "--trials",
            "500",
            "--seed",
            "42",
            "--output-dir",
            str(out_core),
            "--no-gamblers-ruin",
        ]
    )
    assert exit_core == 0
    core_payload = json.loads((out_core / "summary.json").read_text(encoding="utf-8"))
    assert "gamblers_ruin" not in core_payload
    assert len(core_payload["metadata"]["generated_plots"]) == 4
