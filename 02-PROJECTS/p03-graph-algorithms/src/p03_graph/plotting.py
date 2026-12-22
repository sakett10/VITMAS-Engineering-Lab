"""Annotated Matplotlib visualisations for P03 Graph Algorithm Laboratory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from p03_graph.algorithms import measure_runtime_scaling

_ANNOTATION_BOX = {
    "boxstyle": "round,pad=0.35",
    "facecolor": "white",
    "edgecolor": "#94a3b8",
    "alpha": 0.92,
}


def _validate_summary(summary: Any) -> dict[str, Any]:
    if not isinstance(summary, dict):
        raise ValueError("summary must be a dictionary")
    for key in ("metadata", "oracle_checks", "fixtures", "scaling_benchmarks"):
        if key not in summary:
            raise ValueError(f"summary missing required '{key}' field")
    if not isinstance(summary["oracle_checks"], dict) or not summary["oracle_checks"]:
        raise ValueError("summary['oracle_checks'] must be a non-empty dict")
    if not isinstance(summary["scaling_benchmarks"], list) or not summary["scaling_benchmarks"]:
        raise ValueError("summary['scaling_benchmarks'] must be a non-empty list")
    if "small_mst_oracle" not in summary["fixtures"]:
        raise ValueError("summary['fixtures'] missing 'small_mst_oracle'")
    return summary


def plot_oracle_parity(summary: dict[str, Any], output_path: Path) -> Path:
    """Plot oracle parity scorecard and MST oracle weight comparison."""
    data = _validate_summary(summary)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = data["metadata"]
    checks = data["oracle_checks"]
    fixtures = data["fixtures"]
    small_mst = fixtures["small_mst_oracle"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=150)

    # Left panel: Oracle check scorecard
    labels = [name.replace("_", " ").title() for name in checks]
    statuses = [1 if bool(v) else 0 for v in checks.values()]
    colors = ["#16a34a" if s == 1 else "#dc2626" for s in statuses]
    y_pos = np.arange(len(labels))

    ax1.barh(y_pos, statuses, color=colors, height=0.58, alpha=0.88)
    for y, s in zip(y_pos, statuses, strict=True):
        ax1.text(
            0.5,
            y,
            "PASS" if s == 1 else "FAIL",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8.5,
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 1.15)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["FAIL", "PASS"])
    ax1.set_title(f"Oracle & Edge-Case Verification ({sum(statuses)}/{len(statuses)} PASS)")
    ax1.grid(True, axis="x", alpha=0.25, linestyle=":")

    disc = fixtures["disconnected_graph"]
    ax1.text(
        0.98,
        0.04,
        (
            f"Disconnected: {disc['components']['component_count']} components\n"
            f"Forest weight: {disc['kruskal_forest']['total_weight']:.2f}\n"
            f"Neg cycle guard: {fixtures['signed_and_negative_cycle']['negative_cycle_detected']}"
        ),
        transform=ax1.transAxes,
        fontsize=8.0,
        ha="right",
        va="bottom",
        bbox=_ANNOTATION_BOX,
    )

    # Right panel: Small MST Oracle weight comparison
    oracle_names = ["Kruskal", "Prim", "Brute-Force", "SciPy"]
    oracle_vals = [
        float(small_mst["kruskal_weight"]),
        float(small_mst["prim_weight"]),
        float(small_mst["brute_force_weight"]),
        float(small_mst["scipy_weight"]),
    ]
    x_pos = np.arange(len(oracle_names))
    bar_colors = ["#2563eb", "#0d9488", "#9333ea", "#64748b"]
    bars = ax2.bar(x_pos, oracle_vals, color=bar_colors, width=0.55, alpha=0.9)
    for bar, val in zip(bars, oracle_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.5,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
        )

    max_diff = max(oracle_vals) - min(oracle_vals)
    undir_mst_w = float(fixtures["undirected_connected"]["kruskal_mst"]["total_weight"])
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(oracle_names)
    ax2.set_ylim(0.0, max(oracle_vals) * 1.32)
    ax2.set_title(
        f"Small MST Oracle Parity (n={small_mst['num_nodes']}, m={small_mst['num_edges']})"
    )
    ax2.set_ylabel("Total Spanning Tree Weight")
    ax2.grid(True, axis="y", alpha=0.3, linestyle=":")
    ax2.text(
        0.03,
        0.96,
        (
            f"Max Oracle Diff: {max_diff:.2e}\n"
            f"12-Node Connected MST: {undir_mst_w:.4f}"
        ),
        transform=ax2.transAxes,
        fontsize=8.5,
        verticalalignment="top",
        bbox=_ANNOTATION_BOX,
    )

    fig.suptitle(
        f"P03 Oracle & Edge-Case Parity | seed={meta.get('seed')} | {meta.get('spec_status')}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_runtime_scaling(
    summary: dict[str, Any],
    output_path: Path,
    timings: list[dict[str, Any]] | None = None,
) -> Path:
    """Plot empirical median wall-clock runtime scaling across deterministic graphs."""
    data = _validate_summary(summary)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = data["metadata"]
    scaling_rows = data["scaling_benchmarks"]
    if timings is None:
        sizes = tuple(int(r["num_nodes"]) for r in scaling_rows)
        timings = measure_runtime_scaling(seed=int(meta["seed"]), sizes=sizes)

    v_vals = np.array([r["num_nodes"] for r in timings], dtype=np.int64)
    e_vals = np.array([r["num_edges"] for r in timings], dtype=np.int64)
    d_ms = np.array([r["dijkstra_ms"] for r in timings], dtype=np.float64)
    bf_ms = np.array([r["bellman_ford_ms"] for r in timings], dtype=np.float64)
    kr_ms = np.array([r["kruskal_ms"] for r in timings], dtype=np.float64)
    pr_ms = np.array([r["prim_ms"] for r in timings], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=150)

    # Left panel: Log-scale all 4 algorithms
    ax1.plot(v_vals, np.maximum(bf_ms, 1e-4), marker="s", color="#dc2626", linewidth=1.8, label="Bellman-Ford")
    ax1.plot(v_vals, np.maximum(d_ms, 1e-4), marker="o", color="#2563eb", linewidth=1.8, label="Dijkstra")
    ax1.plot(v_vals, np.maximum(pr_ms, 1e-4), marker="^", color="#16a34a", linewidth=1.8, label="Prim MST")
    ax1.plot(v_vals, np.maximum(kr_ms, 1e-4), marker="d", color="#9333ea", linewidth=1.8, label="Kruskal MST")
    ax1.set_yscale("log")
    ax1.set_xticks(v_vals)
    ax1.set_xticklabels([f"{v}\n(E={e})" for v, e in zip(v_vals, e_vals, strict=True)], fontsize=8.2)
    ax1.set_title("Empirical Median Wall-Clock Time (Log Scale)")
    ax1.set_xlabel("Graph Size V (and Edge Count E, p=0.35)")
    ax1.set_ylabel("Median Wall-Clock Time (ms)")
    ax1.grid(True, alpha=0.3, linestyle=":")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax1.text(
        0.97,
        0.04,
        "Empirical wall-clock median (3 runs, Python 3.14)\nMeasured runtimes only; not asymptotic proof",
        transform=ax1.transAxes,
        fontsize=7.8,
        ha="right",
        va="bottom",
        bbox=_ANNOTATION_BOX,
    )

    # Right panel: Linear-scale Dijkstra, Kruskal, Prim
    ax2.plot(v_vals, d_ms, marker="o", color="#2563eb", linewidth=1.8, label="Dijkstra")
    ax2.plot(v_vals, pr_ms, marker="^", color="#16a34a", linewidth=1.8, label="Prim MST")
    ax2.plot(v_vals, kr_ms, marker="d", color="#9333ea", linewidth=1.8, label="Kruskal MST")
    ax2.set_xticks(v_vals)
    ax2.set_xticklabels([str(v) for v in v_vals])
    ax2.set_title("Shortest-Path (Dijkstra) & MST Empirical Scaling")
    ax2.set_xlabel("Graph Size V")
    ax2.set_ylabel("Median Wall-Clock Time (ms)")
    ax2.grid(True, alpha=0.3, linestyle=":")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    last = timings[-1]
    all_parity = all(r["shortest_path_parity"] and r["mst_parity"] for r in scaling_rows)
    ax2.text(
        0.03,
        0.72,
        (
            f"At V={last['num_nodes']}, E={last['num_edges']}:\n"
            f"Dijkstra={last['dijkstra_ms']:.3f} ms | BF={last['bellman_ford_ms']:.3f} ms\n"
            f"Kruskal={last['kruskal_ms']:.3f} ms | Prim={last['prim_ms']:.3f} ms\n"
            f"Oracle Parity (all sizes): {all_parity}"
        ),
        transform=ax2.transAxes,
        fontsize=8.0,
        verticalalignment="top",
        bbox=_ANNOTATION_BOX,
    )

    fig.suptitle(
        f"P03 Empirical Runtime Scaling | seed={meta.get('seed')} | {meta.get('spec_status')}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_plots_from_summary(
    summary: dict[str, Any],
    output_dir: Path,
    timings: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Generate Pass 2 Matplotlib figures strictly from summary dict (+ empirical timings)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parity_path = plot_oracle_parity(summary, out_dir / "oracle_parity.png")
    scaling_path = plot_runtime_scaling(
        summary, out_dir / "runtime_scaling.png", timings=timings
    )
    return {
        "oracle_parity": parity_path,
        "runtime_scaling": scaling_path,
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
