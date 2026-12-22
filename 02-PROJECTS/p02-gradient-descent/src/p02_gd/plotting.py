"""Annotated Matplotlib visualisations generated strictly from P02 summary JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_OPT_ORDER = ("batch_gd", "sgd", "momentum", "adam")
_OPT_STYLE: dict[str, dict[str, Any]] = {
    "batch_gd": {"label": "Batch GD", "color": "#2563eb", "linestyle": "-", "linewidth": 1.8},
    "sgd": {"label": "SGD (minibatch/noisy)", "color": "#f97316", "linestyle": "-", "linewidth": 1.5},
    "momentum": {"label": "Momentum", "color": "#16a34a", "linestyle": "--", "linewidth": 1.8},
    "adam": {"label": "Adam", "color": "#9333ea", "linestyle": "-.", "linewidth": 1.8},
}
_ANNOTATION_BOX = {
    "boxstyle": "round,pad=0.35",
    "facecolor": "white",
    "edgecolor": "#94a3b8",
    "alpha": 0.92,
}


def _validate_summary(summary: Any) -> dict[str, Any]:
    if not isinstance(summary, dict):
        raise ValueError("summary must be a dictionary")
    for key in ("metadata", "benchmarks"):
        if key not in summary or not isinstance(summary[key], dict):
            raise ValueError(f"summary missing required '{key}' mapping")
    benchmarks = summary["benchmarks"]
    for bench_name in ("convex_quadratic", "linear_regression_mse", "rosenbrock"):
        if bench_name not in benchmarks or "optimizers" not in benchmarks[bench_name]:
            raise ValueError(f"summary['benchmarks'] missing '{bench_name}' optimizers")
    return summary


def _extract_series(opt_dict: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    checkpoints = opt_dict.get("trajectory_checkpoints")
    if not checkpoints:
        raise ValueError(f"Optimizer '{opt_dict.get('optimizer')}' has no trajectory_checkpoints")
    steps = np.array([pt["step"] for pt in checkpoints], dtype=np.int64)
    losses = np.array([pt["loss"] for pt in checkpoints], dtype=np.float64)
    gnorms = np.array([pt["grad_norm"] for pt in checkpoints], dtype=np.float64)
    coords = np.array([pt["x"] for pt in checkpoints], dtype=np.float64)
    return steps, losses, gnorms, coords


def plot_convergence_curves(summary: dict[str, Any], output_path: Path) -> Path:
    """Plot log-scale convergence curves across all 3 benchmarks from summary data."""
    data = _validate_summary(summary)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = data["metadata"]
    benchmarks = data["benchmarks"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=150)
    panel_specs = [
        (
            "convex_quadratic",
            "Convex Quadratic (kappa = 10)",
            "Suboptimality Gap f(x) - f*",
            True,
        ),
        (
            "linear_regression_mse",
            "Linear Regression MSE (n=200, d=4)",
            "Suboptimality Gap f(w) - f*",
            True,
        ),
        (
            "rosenbrock",
            "Rosenbrock Valley (d=2, b=100)",
            "Objective Value f(x)",
            False,
        ),
    ]

    for ax, (bench_key, title, ylabel, use_gap) in zip(axes, panel_specs, strict=True):
        bench = benchmarks[bench_key]
        f_star = float(bench.get("f_star", 0.0) or 0.0)
        opts = bench["optimizers"]

        for opt_key in _OPT_ORDER:
            if opt_key not in opts:
                continue
            steps, losses, _, _ = _extract_series(opts[opt_key])
            y_vals = np.maximum(losses - f_star, 1e-16) if use_gap else np.maximum(losses, 1e-16)
            style = _OPT_STYLE[opt_key]
            ax.plot(
                steps,
                y_vals,
                label=style["label"],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
            )

        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.legend(loc="upper right", fontsize=8.2, frameon=True)

        if bench_key in ("convex_quadratic", "linear_regression_mse"):
            sgd_res = opts["sgd"]
            bgd_res = opts["batch_gd"]
            mom_res = opts["momentum"]
            adam_res = opts["adam"]
            note = (
                f"Converged: BGD={bgd_res['iterations_run']} | Mom={mom_res['iterations_run']} | "
                f"Adam={adam_res['iterations_run']}\n"
                f"SGD conv={sgd_res['converged']} (||g||={sgd_res['grad_norm_final']:.2e} noise floor)"
            )
            ax.text(
                0.03,
                0.04,
                note,
                transform=ax.transAxes,
                fontsize=7.8,
                verticalalignment="bottom",
                bbox=_ANNOTATION_BOX,
            )
        else:
            mom_res = opts["momentum"]
            adam_res = opts["adam"]
            bgd_res = opts["batch_gd"]
            note = (
                f"At {meta['max_iters']} iters (all conv=False):\n"
                f"Mom f={mom_res['f_final']:.3e} | Adam f={adam_res['f_final']:.3e}\n"
                f"BGD f={bgd_res['f_final']:.3f} (narrow valley)"
            )
            ax.text(
                0.03,
                0.04,
                note,
                transform=ax.transAxes,
                fontsize=7.8,
                verticalalignment="bottom",
                bbox=_ANNOTATION_BOX,
            )

    fig.suptitle(
        f"P02 Optimizer Convergence Curves | seed={meta.get('seed')} | "
        f"max_iters={meta.get('max_iters')} | {meta.get('spec_status')}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_rosenbrock_trajectories(summary: dict[str, Any], output_path: Path) -> Path:
    """Plot 2D Rosenbrock contour trajectories and gradient-norm decay."""
    data = _validate_summary(summary)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = data["metadata"]
    rosen = data["benchmarks"]["rosenbrock"]
    opts = rosen["optimizers"]
    tol = float(meta.get("tol", 1e-6))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

    # Left panel: 2D Rosenbrock contours + optimizer paths
    gx = np.linspace(-1.5, 1.5, 240)
    gy = np.linspace(-0.3, 1.8, 240)
    xx, yy = np.meshgrid(gx, gy)
    zz = (1.0 - xx) ** 2 + 100.0 * (yy - xx**2) ** 2
    levels = np.logspace(-2.0, 3.5, 28)
    ax1.contour(xx, yy, zz, levels=levels, cmap="Greys", alpha=0.55, linewidths=0.8)
    ax1.plot(gx, gx**2, color="#94a3b8", linestyle=":", linewidth=1.2, label="Valley y = x^2")

    for opt_key in _OPT_ORDER:
        if opt_key not in opts:
            continue
        _, _, _, coords = _extract_series(opts[opt_key])
        style = _OPT_STYLE[opt_key]
        ax1.plot(
            coords[:, 0],
            coords[:, 1],
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            marker="o",
            markersize=2.8,
        )

    start_pt = opts["batch_gd"]["trajectory_checkpoints"][0]["x"]
    x_star = rosen.get("x_star", [1.0, 1.0])
    ax1.scatter([start_pt[0]], [start_pt[1]], color="#111827", s=55, zorder=6, label="Start (-1.2, 1.0)")
    ax1.scatter([x_star[0]], [x_star[1]], color="#dc2626", marker="*", s=120, zorder=7, label="Optimum (1.0, 1.0)")

    ax1.set_xlim(-1.5, 1.5)
    ax1.set_ylim(-0.3, 1.8)
    ax1.set_title("Rosenbrock 2D Contours & Optimizer Trajectories")
    ax1.set_xlabel("x_1")
    ax1.set_ylabel("x_2")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Right panel: Gradient norm vs iteration
    for opt_key in _OPT_ORDER:
        if opt_key not in opts:
            continue
        steps, _, gnorms, _ = _extract_series(opts[opt_key])
        style = _OPT_STYLE[opt_key]
        ax2.plot(
            steps,
            np.maximum(gnorms, 1e-16),
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
        )

    ax2.axhline(tol, color="#dc2626", linestyle="--", linewidth=1.2, label=f"tol = {tol:.0e}")
    ax2.set_yscale("log")
    ax2.set_title("Rosenbrock Gradient Norm ||g||_2")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("||g(x)||_2 (log scale)")
    ax2.grid(True, alpha=0.3, linestyle=":")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax2.text(
        0.03,
        0.16,
        (
            f"Final ||g|| at {meta['max_iters']} iters:\n"
            f"Mom={opts['momentum']['grad_norm_final']:.3e} | Adam={opts['adam']['grad_norm_final']:.3e}\n"
            f"BGD={opts['batch_gd']['grad_norm_final']:.3e} | SGD={opts['sgd']['grad_norm_final']:.3e}"
        ),
        transform=ax2.transAxes,
        fontsize=8.2,
        verticalalignment="bottom",
        bbox=_ANNOTATION_BOX,
    )

    fig.suptitle(
        f"P02 Rosenbrock Valley Diagnostics | seed={meta.get('seed')} | {meta.get('spec_status')}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_plots_from_summary(
    summary: dict[str, Any], output_dir: Path
) -> dict[str, Path]:
    """Generate all Pass 2 Matplotlib figures strictly from an in-memory summary dict."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conv_path = plot_convergence_curves(summary, out_dir / "convergence_curves.png")
    rosen_path = plot_rosenbrock_trajectories(summary, out_dir / "rosenbrock_trajectories.png")
    return {
        "convergence_curves": conv_path,
        "rosenbrock_trajectories": rosen_path,
    }


def generate_plots_from_json(
    summary_path: Path, output_dir: Path | None = None
) -> dict[str, Path]:
    """Read summary JSON from disk and generate all Pass 2 figures."""
    src = Path(summary_path)
    if not src.is_file():
        raise FileNotFoundError(f"Summary JSON not found: {src}")
    payload = json.loads(src.read_text(encoding="utf-8"))
    target_dir = src.parent if output_dir is None else Path(output_dir)
    return generate_plots_from_summary(payload, target_dir)
