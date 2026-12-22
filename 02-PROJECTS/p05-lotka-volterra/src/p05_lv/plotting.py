"""Annotated Matplotlib visualisations for P05 Lotka-Volterra Predator-Prey model."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from p05_lv.solver import LotkaVolterraParams, ODESolution, equilibrium_point

_ANNOTATION_BOX = {
    "boxstyle": "round,pad=0.35",
    "facecolor": "white",
    "edgecolor": "#94a3b8",
    "alpha": 0.92,
}


def plot_population_vs_time(
    euler_sol: ODESolution,
    rk4_sol: ODESolution,
    params: LotkaVolterraParams,
    output_path: Path,
) -> Path:
    """Plot prey and predator populations over time comparing RK4 vs Euler."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), dpi=150, sharex=True)

    ax1.plot(rk4_sol.t, rk4_sol.x, color="#2563eb", linewidth=1.8, label="Prey x(t) [RK4]")
    ax1.plot(euler_sol.t, euler_sol.x, color="#93c5fd", linestyle="--", linewidth=1.3, label="Prey x(t) [Euler]")
    ax1.plot(rk4_sol.t, rk4_sol.y, color="#dc2626", linewidth=1.8, label="Predator y(t) [RK4]")
    ax1.plot(euler_sol.t, euler_sol.y, color="#fca5a5", linestyle="--", linewidth=1.3, label="Predator y(t) [Euler]")
    ax1.set_title(
        f"Lotka-Volterra Populations vs. Time (dt={rk4_sol.dt}, alpha={params.alpha}, "
        f"beta={params.beta}, gamma={params.gamma}, delta={params.delta})"
    )
    ax1.set_ylabel("Population")
    ax1.grid(True, alpha=0.3, linestyle=":")
    ax1.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)

    ax2.plot(
        euler_sol.t,
        np.abs(euler_sol.hamiltonian - euler_sol.hamiltonian[0]),
        color="#f97316",
        linewidth=1.5,
        label=f"Euler |Delta V| (max={euler_sol.max_hamiltonian_drift:.3e})",
    )
    ax2.plot(
        rk4_sol.t,
        np.maximum(np.abs(rk4_sol.hamiltonian - rk4_sol.hamiltonian[0]), 1e-15),
        color="#16a34a",
        linewidth=1.6,
        label=f"RK4 |Delta V| (max={rk4_sol.max_hamiltonian_drift:.3e})",
    )
    ax2.set_yscale("log")
    ax2.set_title("Conserved Hamiltonian Invariant Drift |V(t) - V(0)|")
    ax2.set_xlabel("Time t")
    ax2.set_ylabel("Absolute Drift (log)")
    ax2.grid(True, alpha=0.3, linestyle=":")
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_phase_portrait(
    euler_sol: ODESolution,
    rk4_sol: ODESolution,
    params: LotkaVolterraParams,
    output_path: Path,
) -> Path:
    """Plot Predator y(t) vs Prey x(t) phase portrait with equilibrium & start markers."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    eq_x, eq_y = equilibrium_point(params)
    fig, ax = plt.subplots(figsize=(8.2, 6.2), dpi=150)

    ax.plot(euler_sol.x, euler_sol.y, color="#f97316", linestyle="--", linewidth=1.3, alpha=0.85, label="Euler (spirals outward)")
    ax.plot(rk4_sol.x, rk4_sol.y, color="#2563eb", linewidth=1.8, label="RK4 (closed periodic orbit)")
    ax.scatter([params.x0], [params.y0], color="#111827", s=60, zorder=5, label=f"Start ({params.x0:.0f}, {params.y0:.0f})")
    ax.scatter([eq_x], [eq_y], color="#dc2626", marker="*", s=140, zorder=6, label=f"Equilibrium ({eq_x:.0f}, {eq_y:.0f})")

    ax.set_title("Lotka-Volterra Phase Portrait: Predator y(t) vs. Prey x(t)")
    ax.set_xlabel("Prey Population x(t)")
    ax.set_ylabel("Predator Population y(t)")
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.text(
        0.03,
        0.96,
        (
            f"RK4 Hamiltonian max drift: {rk4_sol.max_hamiltonian_drift:.2e}\n"
            f"Euler Hamiltonian max drift: {euler_sol.max_hamiltonian_drift:.2e}"
        ),
        transform=ax.transAxes,
        fontsize=8.5,
        verticalalignment="top",
        bbox=_ANNOTATION_BOX,
    )

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
