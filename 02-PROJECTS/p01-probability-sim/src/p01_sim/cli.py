"""CLI runner for P01 Probability Simulation Laboratory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from p01_sim.gamblers_ruin import simulate_gamblers_ruin
from p01_sim.metrics import (
    validate_non_negative_int,
    validate_positive_int,
    validate_probability,
)
from p01_sim.plotting import (
    plot_birthday_problem,
    plot_coin_dice,
    plot_gamblers_ruin,
    plot_monte_carlo_pi,
    plot_monty_hall,
)
from p01_sim.simulations import (
    simulate_birthday_problem,
    simulate_coin_and_dice,
    simulate_monte_carlo_pi,
    simulate_monty_hall,
    spawn_simulation_rngs,
)

_SIM_NAMES = (
    "coin_dice",
    "birthday",
    "monte_carlo_pi",
    "monty_hall",
    "gamblers_ruin",
)


def run_all(
    trials: int = 50_000,
    seed: int = 42,
    output_dir: Path = Path("outputs"),
    include_gamblers_ruin: bool = True,
    ruin_trials: int | None = None,
    ruin_start: int = 10,
    ruin_target: int = 20,
    ruin_prob: float = 0.5,
) -> dict[str, Any]:
    """Run all configured simulations, generate plots, and write summary.json."""
    n_trials = validate_positive_int("trials", trials)
    base_seed = validate_non_negative_int("seed", seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    r_trials = n_trials if ruin_trials is None else validate_positive_int("ruin_trials", ruin_trials)
    validate_non_negative_int("ruin_start", ruin_start)
    validate_positive_int("ruin_target", ruin_target)
    validate_probability("ruin_prob", ruin_prob)

    child_seeds, rngs = spawn_simulation_rngs(base_seed, _SIM_NAMES)

    coin_dice = simulate_coin_and_dice(n_trials, rngs["coin_dice"])
    birthday = simulate_birthday_problem(n_trials, rngs["birthday"], min_n=1, max_n=80, days=365)
    mc_pi = simulate_monte_carlo_pi(n_trials, rngs["monte_carlo_pi"])
    monty_hall = simulate_monty_hall(n_trials, rngs["monty_hall"], doors=3)

    generated_plots: list[str] = [
        str(plot_coin_dice(coin_dice, out_dir / "coin_dice_convergence.png").name),
        str(plot_birthday_problem(birthday, out_dir / "birthday_paradox.png").name),
        str(plot_monte_carlo_pi(mc_pi, out_dir / "monte_carlo_pi.png").name),
        str(plot_monty_hall(monty_hall, out_dir / "monty_hall.png").name),
    ]

    summary: dict[str, Any] = {
        "metadata": {
            "seed": int(base_seed),
            "trials": int(n_trials),
            "child_seeds": child_seeds,
            "generated_plots": generated_plots,
        },
        "coin_dice": coin_dice.to_summary_dict(),
        "birthday": birthday.to_summary_dict(),
        "monte_carlo_pi": mc_pi.to_summary_dict(),
        "monty_hall": monty_hall.to_summary_dict(),
    }

    if include_gamblers_ruin:
        ruin_res = simulate_gamblers_ruin(
            r_trials,
            rngs["gamblers_ruin"],
            start_wealth=ruin_start,
            target_wealth=ruin_target,
            p_win=ruin_prob,
        )
        ruin_plot = plot_gamblers_ruin(ruin_res, out_dir / "gamblers_ruin.png")
        generated_plots.append(str(ruin_plot.name))
        summary["gamblers_ruin"] = ruin_res.to_summary_dict()

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for p01_sim CLI."""
    parser = argparse.ArgumentParser(
        prog="p01_sim.cli",
        description="Run VITMAS P01 probability simulations and generate plots/summary.",
    )
    parser.add_argument("--trials", type=int, default=50_000, help="Trials per simulation.")
    parser.add_argument("--seed", type=int, default=42, help="Base SeedSequence integer.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for summary.json and PNG plots.",
    )
    parser.add_argument(
        "--no-gamblers-ruin",
        action="store_true",
        help="Skip optional Gambler's Ruin simulation.",
    )
    parser.add_argument("--ruin-trials", type=int, default=None, help="Gambler's Ruin trials.")
    parser.add_argument("--ruin-start", type=int, default=10, help="Initial wealth.")
    parser.add_argument("--ruin-target", type=int, default=20, help="Target wealth.")
    parser.add_argument("--ruin-prob", type=float, default=0.5, help="Single-step win prob.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_all(
        trials=args.trials,
        seed=args.seed,
        output_dir=args.output_dir,
        include_gamblers_ruin=not args.no_gamblers_ruin,
        ruin_trials=args.ruin_trials,
        ruin_start=args.ruin_start,
        ruin_target=args.ruin_target,
        ruin_prob=args.ruin_prob,
    )

    cd = summary["coin_dice"]
    bd = summary["birthday"]
    pi_s = summary["monte_carlo_pi"]
    mh = summary["monty_hall"]

    print(f"P01 Probability Simulation Laboratory | trials={args.trials:,} | seed={args.seed}")
    print("-" * 76)
    print(
        f"Coin Heads     : exp={cd['coin']['experimental_heads_prob']:.6f} "
        f"| theo={cd['coin']['theoretical_heads_prob']:.6f} "
        f"| abs_err={cd['coin']['absolute_error']:.6f}"
    )
    print(
        f"Fair Die (1..6): max_err={cd['die']['max_face_abs_error']:.6f} "
        f"| theo={cd['die']['theoretical_face_prob']:.6f} "
        f"| chi2_p={cd['die']['chi_square_pvalue']:.4f}"
    )
    print(
        f"Birthday (1-80): max_err={bd['max_abs_error']:.6f} "
        f"| rmse={bd['rmse']:.6f} "
        f"| 50%_n={bd['experimental_first_n_ge_50pct']} (theo {bd['theoretical_first_n_ge_50pct']})"
    )
    print(
        f"Monte Carlo pi : exp={pi_s['experimental_pi']:.6f} "
        f"| theo={pi_s['theoretical_pi']:.6f} "
        f"| abs_err={pi_s['absolute_error']:.6f}"
    )
    print(
        f"Monty Stay     : exp={mh['stay']['experimental_win_rate']:.6f} "
        f"| theo={mh['stay']['theoretical_win_rate']:.6f} "
        f"| abs_err={mh['stay']['absolute_error']:.6f}"
    )
    print(
        f"Monty Switch   : exp={mh['switch']['experimental_win_rate']:.6f} "
        f"| theo={mh['switch']['theoretical_win_rate']:.6f} "
        f"| abs_err={mh['switch']['absolute_error']:.6f}"
    )
    if "gamblers_ruin" in summary:
        gr = summary["gamblers_ruin"]
        print(
            f"Gambler's Ruin : exp={gr['experimental_ruin_prob']:.6f} "
            f"| theo={gr['theoretical_ruin_prob']:.6f} "
            f"| mean_steps={gr['experimental_mean_steps']:.2f} "
            f"(theo {gr['theoretical_expected_steps']:.2f})"
        )
    print("-" * 76)
    print(f"Outputs written to: {Path(args.output_dir).resolve()}")
    print("Generated plots:", ", ".join(summary["metadata"]["generated_plots"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
