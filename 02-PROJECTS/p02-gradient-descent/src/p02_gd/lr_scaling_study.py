"""From-scratch NumPy 3-learning-rate & feature-scaling study (PDF AI/ML Task 1)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from p02_gd.objectives import validate_non_negative_int, validate_positive_float, validate_positive_int

_ANNOTATION_BOX = {
    "boxstyle": "round,pad=0.35",
    "facecolor": "white",
    "edgecolor": "#94a3b8",
    "alpha": 0.92,
}


def fit_linear_gd(
    x: np.ndarray,
    y: np.ndarray,
    lr: float,
    max_iters: int = 300,
    divergence_threshold: float = 1e12,
) -> dict[str, Any]:
    """From-scratch NumPy batch gradient descent for linear regression MSE."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    step_lr = validate_positive_float("lr", lr)
    n_iters = validate_positive_int("max_iters", max_iters)

    n_samples, n_features = x_arr.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0

    losses: list[float] = []
    diverged = False
    diverged_at_step: int | None = None

    for step in range(n_iters + 1):
        preds = x_arr @ w + b
        err = preds - y_arr
        mse = float(np.mean(err * err))
        if not math.isfinite(mse) or mse > divergence_threshold:
            diverged = True
            diverged_at_step = step
            losses.append(min(divergence_threshold, mse) if math.isfinite(mse) else divergence_threshold)
            break
        losses.append(mse)
        if step == n_iters:
            break

        grad_w = (2.0 / n_samples) * (x_arr.T @ err)
        grad_b = (2.0 / n_samples) * float(np.sum(err))
        w = w - step_lr * grad_w
        b = b - step_lr * grad_b

    final_preds = x_arr @ w + b
    final_err = final_preds - y_arr
    if diverged:
        metrics = {
            "mse": float(losses[-1]),
            "rmse": float(math.sqrt(losses[-1])),
            "mae": float(losses[-1]),
            "r2": -1.0,
        }
    else:
        ss_res = float(np.sum(final_err * final_err))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        mse_val = float(np.mean(final_err * final_err))
        metrics = {
            "mse": mse_val,
            "rmse": float(math.sqrt(mse_val)),
            "mae": float(np.mean(np.abs(final_err))),
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 0.0,
        }

    return {
        "lr": float(step_lr),
        "max_iters": int(n_iters),
        "steps_recorded": int(len(losses) - 1),
        "diverged": bool(diverged),
        "diverged_at_step": diverged_at_step,
        "loss_initial": float(losses[0]),
        "loss_final": float(losses[-1]),
        "losses": [float(v) for v in losses],
        "weights": [float(v) for v in w],
        "bias": float(b),
        "metrics": metrics,
    }


def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    scale = np.where(std > 1e-12, std, 1.0)
    return (x - mean) / scale, mean, scale


def run_lr_and_scaling_study(seed: int = 42, max_iters: int = 300) -> dict[str, Any]:
    """Run 3-LR experiment, unscaled-vs-standardized comparison, and 1D regression fit."""
    base_seed = validate_non_negative_int("seed", seed)
    n_iters = validate_positive_int("max_iters", max_iters)
    rng = np.random.default_rng(np.random.SeedSequence(base_seed))

    # Multi-scale 3-feature dataset (~1, ~100, ~0.05 scales)
    n_multi = 200
    x_raw = np.column_stack(
        [
            rng.normal(0.0, 1.0, size=n_multi),
            rng.normal(50.0, 80.0, size=n_multi),
            rng.normal(0.0, 0.05, size=n_multi),
        ]
    )
    true_w = np.array([2.5, 0.08, -30.0], dtype=np.float64)
    y_multi = x_raw @ true_w + 4.0 + rng.normal(0.0, 0.8, size=n_multi)
    x_std, x_mean, x_scale = _standardize(x_raw)

    lr_runs = {
        "too_small": fit_linear_gd(x_std, y_multi, lr=0.002, max_iters=n_iters),
        "well_suited": fit_linear_gd(x_std, y_multi, lr=0.1, max_iters=n_iters),
        "too_large": fit_linear_gd(x_std, y_multi, lr=2.1, max_iters=n_iters),
    }

    scaling_runs = {
        "unscaled_unstable_lr_0.01": fit_linear_gd(x_raw, y_multi, lr=0.01, max_iters=n_iters),
        "unscaled_safe_lr_5e-5": fit_linear_gd(x_raw, y_multi, lr=5e-5, max_iters=n_iters),
        "standardized_lr_0.1": lr_runs["well_suited"],
    }

    # 1D regression line visualization dataset
    n_1d = 120
    x_1d = rng.uniform(0.0, 10.0, size=(n_1d, 1))
    y_1d = 3.2 * x_1d[:, 0] + 7.5 + rng.normal(0.0, 1.4, size=n_1d)
    x_1d_std, m1, s1 = _standardize(x_1d)
    fit_1d = fit_linear_gd(x_1d_std, y_1d, lr=0.1, max_iters=n_iters)
    w_orig = fit_1d["weights"][0] / float(s1[0])
    b_orig = fit_1d["bias"] - w_orig * float(m1[0])

    return {
        "metadata": {
            "seed": int(base_seed),
            "max_iters": int(n_iters),
            "n_multi_samples": n_multi,
            "feature_scales_std": [float(v) for v in x_scale],
            "feature_means": [float(v) for v in x_mean],
        },
        "lr_experiment": lr_runs,
        "scaling_experiment": scaling_runs,
        "regression_1d": {
            "x": [float(v) for v in x_1d[:, 0]],
            "y": [float(v) for v in y_1d],
            "slope": float(w_orig),
            "intercept": float(b_orig),
            "metrics": fit_1d["metrics"],
        },
    }


def plot_lr_scaling_comparison(study: dict[str, Any], output_path: Path) -> Path:
    """Plot 3-LR curves, unscaled vs standardized scaling, and 1D learned line."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = study["metadata"]
    lr_exp = study["lr_experiment"]
    sc_exp = study["scaling_experiment"]
    reg1d = study["regression_1d"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)

    # Panel 1: 3 Learning Rates
    for key, label, color, ls in (
        ("too_small", f"Too Small (lr={lr_exp['too_small']['lr']})", "#2563eb", "-"),
        ("well_suited", f"Well-Suited (lr={lr_exp['well_suited']['lr']})", "#16a34a", "-"),
        ("too_large", f"Too Large (lr={lr_exp['too_large']['lr']}, diverged)", "#dc2626", "--"),
    ):
        losses = np.maximum(np.array(lr_exp[key]["losses"], dtype=np.float64), 1e-8)
        ax1.plot(np.arange(losses.size), losses, label=label, color=color, linestyle=ls, linewidth=1.8)
    ax1.set_yscale("log")
    ax1.set_title("Effect of Learning Rate (Standardized Features)")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("MSE Loss (log scale)")
    ax1.grid(True, alpha=0.3, linestyle=":")
    ax1.legend(loc="center right", fontsize=8.0, frameon=True)
    ax1.text(
        0.03,
        0.04,
        (
            f"Final MSE: small={lr_exp['too_small']['loss_final']:.2f}\n"
            f"well_suited={lr_exp['well_suited']['loss_final']:.3f} | "
            f"large diverged@{lr_exp['too_large']['diverged_at_step']}"
        ),
        transform=ax1.transAxes,
        fontsize=7.8,
        verticalalignment="bottom",
        bbox=_ANNOTATION_BOX,
    )

    # Panel 2: Unscaled vs Standardized
    for key, label, color, ls in (
        ("unscaled_unstable_lr_0.01", "Unscaled (lr=0.01, diverged)", "#dc2626", "--"),
        ("unscaled_safe_lr_5e-5", "Unscaled (lr=5e-5, slow)", "#f97316", "-"),
        ("standardized_lr_0.1", "Standardized (lr=0.1, fast)", "#16a34a", "-"),
    ):
        losses = np.maximum(np.array(sc_exp[key]["losses"], dtype=np.float64), 1e-8)
        ax2.plot(np.arange(losses.size), losses, label=label, color=color, linestyle=ls, linewidth=1.8)
    ax2.set_yscale("log")
    ax2.set_title("Unscaled vs. Standardized Features")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("MSE Loss (log scale)")
    ax2.grid(True, alpha=0.3, linestyle=":")
    ax2.legend(loc="center right", fontsize=8.0, frameon=True)
    ax2.text(
        0.03,
        0.04,
        (
            f"Unscaled safe MSE={sc_exp['unscaled_safe_lr_5e-5']['loss_final']:.1f}\n"
            f"Standardized MSE={sc_exp['standardized_lr_0.1']['loss_final']:.3f}"
        ),
        transform=ax2.transAxes,
        fontsize=7.8,
        verticalalignment="bottom",
        bbox=_ANNOTATION_BOX,
    )

    # Panel 3: 1D Learned Regression Line
    x_arr = np.array(reg1d["x"], dtype=np.float64)
    y_arr = np.array(reg1d["y"], dtype=np.float64)
    xs = np.linspace(float(np.min(x_arr)), float(np.max(x_arr)), 100)
    ys = reg1d["slope"] * xs + reg1d["intercept"]
    ax3.scatter(x_arr, y_arr, s=16, alpha=0.65, color="#2563eb", label="Synthetic Data")
    ax3.plot(
        xs,
        ys,
        color="#dc2626",
        linewidth=2.0,
        label=f"Fit: y = {reg1d['slope']:.2f}x + {reg1d['intercept']:.2f}",
    )
    ax3.set_title("1D Linear Regression Fit (From-Scratch GD)")
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")
    ax3.grid(True, alpha=0.3, linestyle=":")
    ax3.legend(loc="upper left", fontsize=8.2, frameon=True)
    m = reg1d["metrics"]
    ax3.text(
        0.97,
        0.04,
        (
            f"MSE={m['mse']:.3f} | RMSE={m['rmse']:.3f}\n"
            f"MAE={m['mae']:.3f} | R2={m['r2']:.4f}"
        ),
        transform=ax3.transAxes,
        fontsize=8.0,
        ha="right",
        va="bottom",
        bbox=_ANNOTATION_BOX,
    )

    fig.suptitle(
        f"P02 From-Scratch GD: Learning Rates & Feature Scaling | seed={meta['seed']}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for 3-LR and scaling comparison study."""
    parser = argparse.ArgumentParser(
        prog="p02_gd.lr_scaling_study",
        description="Run 3-LR and unscaled-vs-standardized GD comparison.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iters", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)

    study = run_lr_and_scaling_study(seed=args.seed, max_iters=args.max_iters)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "lr_scaling_summary.json"
    json_path.write_text(
        json.dumps(study, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    png_path = plot_lr_scaling_comparison(study, out_dir / "lr_scaling_comparison.png")

    print(
        f"P02 LR & Scaling Study | seed={args.seed} | "
        f"well_suited_mse={study['lr_experiment']['well_suited']['loss_final']:.4f} | "
        f"too_large_diverged={study['lr_experiment']['too_large']['diverged']} | "
        f"1d_r2={study['regression_1d']['metrics']['r2']:.4f}"
    )
    print(f"Wrote {json_path.name} and {png_path.name} to {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
