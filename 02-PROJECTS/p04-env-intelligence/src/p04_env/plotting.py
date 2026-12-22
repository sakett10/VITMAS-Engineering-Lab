"""Annotated Matplotlib visualisations for P04 Explainable Environmental Intelligence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_MODEL_ORDER = ("dummy_mean", "linear", "ridge", "random_forest")
_MODEL_LABELS = {
    "dummy_mean": "Dummy Mean",
    "linear": "Linear",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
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
    for key in ("metadata", "cv_results", "explainability"):
        if key not in summary or not isinstance(summary[key], dict):
            raise ValueError(f"summary missing required '{key}' mapping")
    cv = summary["cv_results"]
    for split_name in ("group_kfold", "temporal_forward"):
        if split_name not in cv or not isinstance(cv[split_name], dict):
            raise ValueError(f"summary['cv_results'] missing '{split_name}'")
    for exp_key in ("ridge_group_kfold", "random_forest_group_kfold"):
        if exp_key not in summary["explainability"]:
            raise ValueError(f"summary['explainability'] missing '{exp_key}'")
    return summary


def plot_model_comparison(summary: dict[str, Any], output_path: Path) -> Path:
    """Plot OOF RMSE and 90% conformal coverage across split strategies."""
    data = _validate_summary(summary)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = data["metadata"]
    cv = data["cv_results"]
    models = [m for m in _MODEL_ORDER if m in cv["group_kfold"] and m in cv["temporal_forward"]]
    x = np.arange(len(models))
    width = 0.36

    g_rmse = [float(cv["group_kfold"][m]["oof_metrics"]["rmse"]) for m in models]
    t_rmse = [float(cv["temporal_forward"][m]["oof_metrics"]["rmse"]) for m in models]
    g_cov = [float(cv["group_kfold"][m]["calibration_90pct"]["empirical_coverage"]) for m in models]
    t_cov = [float(cv["temporal_forward"][m]["calibration_90pct"]["empirical_coverage"]) for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=150)

    # Left panel: OOF RMSE
    b1 = ax1.bar(x - width / 2, g_rmse, width, color="#2563eb", label="Group K-Fold")
    b2 = ax1.bar(x + width / 2, t_rmse, width, color="#0d9488", label="Temporal Forward")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.16,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([_MODEL_LABELS[m] for m in models])
    ax1.set_ylim(0.0, max(g_rmse + t_rmse) * 1.28)
    ax1.set_title("Out-of-Fold RMSE by Model & Split Strategy")
    ax1.set_ylabel("OOF RMSE (lower is better)")
    ax1.grid(True, axis="y", alpha=0.3, linestyle=":")
    ax1.legend(loc="upper right", frameon=True)

    ridge_g_r2 = float(cv["group_kfold"]["ridge"]["oof_metrics"]["r2"])
    ridge_t_r2 = float(cv["temporal_forward"]["ridge"]["oof_metrics"]["r2"])
    ax1.text(
        0.03,
        0.96,
        (
            f"Ridge OOF R2: {ridge_g_r2:.3f} (Group) | {ridge_t_r2:.3f} (Temporal)\n"
            f"Provenance: {meta.get('data_provenance')}"
        ),
        transform=ax1.transAxes,
        fontsize=8.2,
        verticalalignment="top",
        bbox=_ANNOTATION_BOX,
    )

    # Right panel: 90% Conformal Coverage
    c1 = ax2.bar(x - width / 2, g_cov, width, color="#2563eb", label="Group K-Fold")
    c2 = ax2.bar(x + width / 2, t_cov, width, color="#0d9488", label="Temporal Forward")
    ax2.axhline(0.90, color="#dc2626", linestyle="--", linewidth=1.4, label="Nominal Target (0.90)")
    for bar in list(c1) + list(c2):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.015,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([_MODEL_LABELS[m] for m in models])
    ax2.set_ylim(0.0, 1.18)
    ax2.set_title("Split-Conformal 90% Interval Empirical Coverage")
    ax2.set_ylabel("Empirical OOF Coverage")
    ax2.grid(True, axis="y", alpha=0.3, linestyle=":")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax2.text(
        0.03,
        0.96,
        (
            f"Observed {min(g_cov + t_cov):.3f}-{max(g_cov + t_cov):.3f} vs 0.90 target:\n"
            "Non-exchangeable stations/seasons + tail-20% cal slice"
        ),
        transform=ax2.transAxes,
        fontsize=8.0,
        verticalalignment="top",
        bbox=_ANNOTATION_BOX,
    )

    fig.suptitle(
        f"P04 Model Performance & Calibration | seed={meta.get('seed')} | "
        f"{meta.get('data_provenance')} | {meta.get('spec_status')}",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_explainability_stability(summary: dict[str, Any], output_path: Path) -> Path:
    """Plot OOF permutation importance stability and intrinsic feature weights."""
    data = _validate_summary(summary)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = data["metadata"]
    ridge_exp = data["explainability"]["ridge_group_kfold"]
    rf_exp = data["explainability"]["random_forest_group_kfold"]

    features = [row["feature"] for row in ridge_exp["consensus_ranking"]]
    y_pos = np.arange(len(features))
    height = 0.36

    def _seed_stats(exp_dict: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        means: list[float] = []
        stds: list[float] = []
        per_seed = exp_dict["per_seed"]
        for feat in features:
            vals = [float(seed_map[feat]["mean_rmse_increase"]) for seed_map in per_seed.values()]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)))
        return np.array(means), np.array(stds)

    ridge_perm, ridge_std = _seed_stats(ridge_exp)
    rf_perm, rf_std = _seed_stats(rf_exp)

    ridge_intr = [float(ridge_exp["intrinsic_importance"][f]) for f in features]
    rf_intr = [float(rf_exp["intrinsic_importance"][f]) for f in features]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=150)

    # Left panel: OOF Permutation Importance
    ax1.barh(
        y_pos - height / 2,
        ridge_perm,
        height,
        xerr=ridge_std,
        color="#2563eb",
        alpha=0.9,
        capsize=3,
        label="Ridge (OOF Perm)",
    )
    ax1.barh(
        y_pos + height / 2,
        rf_perm,
        height,
        xerr=rf_std,
        color="#16a34a",
        alpha=0.9,
        capsize=3,
        label="Random Forest (OOF Perm)",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(features, fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, max(float(np.max(ridge_perm)), float(np.max(rf_perm))) * 1.25)
    ax1.set_title("OOF Permutation Importance (3-Seed Mean +/- Std)")
    ax1.set_xlabel("Mean RMSE Increase on Held-Out Fold")
    ax1.grid(True, axis="x", alpha=0.3, linestyle=":")
    ax1.legend(loc="lower right", frameon=True)
    ax1.text(
        0.97,
        0.35,
        (
            f"3-Seed Rank Stability (min Spearman):\n"
            f"Ridge = {ridge_exp['min_spearman']:.4f} | RF = {rf_exp['min_spearman']:.4f}\n"
            "noise_feature remains ~0"
        ),
        transform=ax1.transAxes,
        fontsize=8.2,
        ha="right",
        va="bottom",
        bbox=_ANNOTATION_BOX,
    )

    # Right panel: Intrinsic Importance
    b1 = ax2.barh(
        y_pos - height / 2,
        ridge_intr,
        height,
        color="#2563eb",
        alpha=0.9,
        label="Ridge |coef| (normalized)",
    )
    b2 = ax2.barh(
        y_pos + height / 2,
        rf_intr,
        height,
        color="#16a34a",
        alpha=0.9,
        label="RF Split Gain (normalized)",
    )
    for bar in list(b1) + list(b2):
        w = bar.get_width()
        ax2.text(
            w + 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{w:.3f}",
            va="center",
            ha="left",
            fontsize=7.8,
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(features, fontsize=9.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, max(ridge_intr + rf_intr) * 1.24)
    ax2.set_title("Normalized Intrinsic Feature Importance")
    ax2.set_xlabel("Normalized Importance Share")
    ax2.grid(True, axis="x", alpha=0.3, linestyle=":")
    ax2.legend(loc="lower right", frameon=True)
    ax2.text(
        0.97,
        0.35,
        (
            "Top drivers agree across OOF & intrinsic:\n"
            f"{features[0]}, {features[1]}"
        ),
        transform=ax2.transAxes,
        fontsize=8.2,
        ha="right",
        va="bottom",
        bbox=_ANNOTATION_BOX,
    )

    fig.suptitle(
        f"P04 Explainability & Stability (Group K-Fold) | seed={meta.get('seed')} | "
        f"{meta.get('data_provenance')} | {meta.get('spec_status')}",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_plots_from_summary(
    summary: dict[str, Any], output_dir: Path
) -> dict[str, Path]:
    """Generate Pass 2 Matplotlib figures strictly from summary dict."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = plot_model_comparison(summary, out_dir / "model_comparison.png")
    explain_path = plot_explainability_stability(
        summary, out_dir / "explainability_stability.png"
    )
    return {
        "model_comparison": model_path,
        "explainability_stability": explain_path,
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
