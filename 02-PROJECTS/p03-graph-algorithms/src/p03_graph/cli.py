"""CLI runner for P03 Graph Algorithm Laboratory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p03_graph.algorithms import measure_runtime_scaling, run_benchmark_suite
from p03_graph.plotting import generate_plots_from_json, generate_plots_from_summary


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for p03_graph CLI."""
    parser = argparse.ArgumentParser(
        prog="p03_graph.cli",
        description="Run P03 graph algorithms, oracle checks, and generate plots.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base SeedSequence integer.")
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

    summary = run_benchmark_suite(seed=args.seed)
    out_path = Path("outputs/summary.json") if args.output is None else Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"P03 Graph Algorithm Laboratory | spec_status={summary['metadata']['spec_status']} "
        f"| seed={args.seed}"
    )
    print("-" * 74)
    for check_name, passed in summary["oracle_checks"].items():
        status = "PASS" if passed else "FAIL"
        print(f"Oracle [{check_name:34s}]: {status}")
    print("-" * 74)
    sm = summary["fixtures"]["small_mst_oracle"]
    print(
        f"Small MST Oracle (n={sm['num_nodes']}, m={sm['num_edges']}): "
        f"Kruskal={sm['kruskal_weight']:.4f} | Prim={sm['prim_weight']:.4f} "
        f"| BruteForce={sm['brute_force_weight']:.4f} | SciPy={sm['scipy_weight']:.4f}"
    )

    if not args.no_plots:
        sizes = tuple(int(row["num_nodes"]) for row in summary["scaling_benchmarks"])
        timings = measure_runtime_scaling(seed=args.seed, sizes=sizes, repeats=3)
        plots = generate_plots_from_summary(summary, out_path.parent, timings=timings)
        print("-" * 74)
        print("Empirical Wall-Clock Median Runtimes (ms, 3 runs):")
        for row in timings:
            print(
                f"  V={row['num_nodes']:3d}, E={row['num_edges']:4d} | "
                f"Dijkstra={row['dijkstra_ms']:.3f}ms | BF={row['bellman_ford_ms']:.3f}ms | "
                f"Kruskal={row['kruskal_ms']:.3f}ms | Prim={row['prim_ms']:.3f}ms"
            )
        print("Generated plots:", ", ".join(p.name for p in plots.values()))

    print("-" * 74)
    print(f"Summary JSON written to: {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
