"""CLI runner for P02 Gradient Descent Laboratory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p02_gd.optimizers import run_benchmark_suite
from p02_gd.plotting import generate_plots_from_json, generate_plots_from_summary


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for p02_gd CLI."""
    parser = argparse.ArgumentParser(
        prog="p02_gd.cli",
        description="Run P02 gradient descent baselines, gradient checks, and plots.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base SeedSequence integer.")
    parser.add_argument("--max-iters", type=int, default=500, help="Maximum iterations.")
    parser.add_argument("--tol", type=float, default=1e-6, help="Gradient norm tolerance.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: outputs/summary.json).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating Matplotlib PNG figures.",
    )
    parser.add_argument(
        "--from-summary",
        type=Path,
        default=None,
        help="Generate plots strictly from an existing summary.json without re-running.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.from_summary is not None:
        plot_dir = args.from_summary.parent if args.output is None else Path(args.output).parent
        plots = generate_plots_from_json(args.from_summary, output_dir=plot_dir)
        print(
            "Generated plots from summary:",
            ", ".join(p.name for p in plots.values()),
        )
        return 0

    summary = run_benchmark_suite(
        seed=args.seed,
        max_iters=args.max_iters,
        tol=args.tol,
    )

    out_path = Path("outputs/summary.json") if args.output is None else Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    generated_plots: list[str] = []
    if not args.no_plots:
        plots = generate_plots_from_summary(summary, out_path.parent)
        generated_plots = [p.name for p in plots.values()]

    print(
        f"P02 Gradient Descent Laboratory | spec_status={summary['metadata']['spec_status']} "
        f"| seed={args.seed} | max_iters={args.max_iters}"
    )
    print("-" * 78)
    for obj_name, chk in summary["gradient_checks"].items():
        status = "PASS" if chk["passed"] else "FAIL"
        print(
            f"GradCheck [{obj_name:21s}]: {status} "
            f"(max_abs={chk['max_abs_error']:.2e}, rel={chk['relative_error']:.2e})"
        )
    print("-" * 78)
    for obj_name, bench in summary["benchmarks"].items():
        print(f"Benchmark: {obj_name}")
        for opt_name, res in bench["optimizers"].items():
            print(
                f"  {opt_name:10s} | iters={res['iterations_run']:3d} "
                f"| f_final={res['f_final']:.6e} "
                f"| ||g||={res['grad_norm_final']:.3e} "
                f"| conv={res['converged']}"
            )
    print("-" * 78)
    print(f"Summary JSON written to: {out_path.resolve()}")
    if generated_plots:
        print("Generated plots:", ", ".join(generated_plots))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
