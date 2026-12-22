"""CLI runner for P05 Lotka-Volterra Predator-Prey Model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p05_lv.plotting import plot_phase_portrait, plot_population_vs_time
from p05_lv.solver import (
    LotkaVolterraParams,
    equilibrium_point,
    solve_euler,
    solve_rk4,
    step_refinement_study,
)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="p05_lv.cli",
        description="Run Lotka-Volterra Euler vs RK4 simulation and generate plots.",
    )
    parser.add_argument("--t-end", type=float, default=100.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--output", type=Path, default=Path("outputs/summary.json"))
    args = parser.parse_args(argv)

    params = LotkaVolterraParams()
    euler_sol = solve_euler(params, t_end=args.t_end, dt=args.dt)
    rk4_sol = solve_rk4(params, t_end=args.t_end, dt=args.dt)
    refinement = step_refinement_study(params, t_end=20.0, dts=(0.04, 0.02, 0.01))
    eq_x, eq_y = equilibrium_point(params)

    summary = {
        "metadata": {
            "task": "VITMAS Applied Maths Task 2 (Lotka-Volterra)",
            "params": {
                "alpha": params.alpha,
                "beta": params.beta,
                "gamma": params.gamma,
                "delta": params.delta,
                "x0": params.x0,
                "y0": params.y0,
            },
            "equilibrium": {"x_star": eq_x, "y_star": eq_y},
            "t_end": float(args.t_end),
            "dt": float(args.dt),
        },
        "euler": euler_sol.to_summary_dict(),
        "rk4": rk4_sol.to_summary_dict(),
        "step_refinement": refinement,
    }

    out_path = Path(args.output)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    p1 = plot_population_vs_time(euler_sol, rk4_sol, params, out_dir / "population_vs_time.png")
    p2 = plot_phase_portrait(euler_sol, rk4_sol, params, out_dir / "phase_portrait.png")

    print(
        f"P05 Lotka-Volterra | dt={args.dt} | t_end={args.t_end} | "
        f"RK4 drift={rk4_sol.max_hamiltonian_drift:.2e} | Euler drift={euler_sol.max_hamiltonian_drift:.2e}"
    )
    print(f"Wrote {out_path.name}, {p1.name}, {p2.name} to {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
