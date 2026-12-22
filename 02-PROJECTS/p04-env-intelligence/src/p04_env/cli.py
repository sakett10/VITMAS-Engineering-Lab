"""CLI runner for P04 Explainable Environmental Intelligence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from p04_env.data import (
    generate_synthetic_env_dataset,
    load_environmental_file,
    validate_non_negative_int,
    validate_positive_int,
)
from p04_env.explain import evaluate_explanation_stability
from p04_env.models import SUPPORTED_MODELS, evaluate_oof_cv, spawn_pipeline_rngs
from p04_env.plotting import generate_plots_from_json, generate_plots_from_summary
from p04_env.splits import group_kfold_splits, temporal_forward_splits


def run_pipeline_suite(
    seed: int = 42,
    input_file: Path | None = None,
    n_splits: int = 4,
) -> dict[str, Any]:
    """Run leak-free group/temporal CV and OOF explainability stability checks."""
    base_seed = validate_non_negative_int("seed", seed)
    k = validate_positive_int("n_splits", n_splits)

    seed_names = (
        "synthetic_data",
        "random_forest",
        "explain_1",
        "explain_2",
        "explain_3",
    )
    child_seeds, _ = spawn_pipeline_rngs(base_seed, seed_names)

    if input_file is None:
        dataset = generate_synthetic_env_dataset(
            n_stations=8,
            steps_per_station=45,
            seed=int(child_seeds["synthetic_data"] % (2**32)),
            missing_rate=0.0,
        )
    else:
        dataset = load_environmental_file(input_file, allow_feature_nans=True)

    group_folds = group_kfold_splits(dataset, n_splits=k)
    temporal_folds = temporal_forward_splits(dataset, n_splits=k)

    cv_results: dict[str, dict[str, Any]] = {
        "group_kfold": {},
        "temporal_forward": {},
    }
    group_model_objects = {}

    for model_name in SUPPORTED_MODELS:
        rf_seed = int(child_seeds["random_forest"] % (2**31 - 1))
        g_res = evaluate_oof_cv(dataset, group_folds, model_name, random_state=rf_seed)
        t_res = evaluate_oof_cv(dataset, temporal_folds, model_name, random_state=rf_seed)
        cv_results["group_kfold"][model_name] = g_res.to_summary_dict()
        cv_results["temporal_forward"][model_name] = t_res.to_summary_dict()
        group_model_objects[model_name] = g_res

    explain_seeds = tuple(
        int(child_seeds[key] % (2**32)) for key in ("explain_1", "explain_2", "explain_3")
    )
    explainability = {
        "ridge_group_kfold": evaluate_explanation_stability(
            dataset,
            group_folds,
            group_model_objects["ridge"].fitted_pipelines,
            seeds=explain_seeds,
            n_repeats=10,
            top_k=3,
        ),
        "random_forest_group_kfold": evaluate_explanation_stability(
            dataset,
            group_folds,
            group_model_objects["random_forest"].fitted_pipelines,
            seeds=explain_seeds,
            n_repeats=10,
            top_k=3,
        ),
    }

    return {
        "metadata": {
            "spec_status": "UNVERIFIED_SPEC",
            "seed": int(base_seed),
            "n_splits": int(k),
            "child_seeds": child_seeds,
            "data_provenance": dataset.provenance,
            "n_samples": dataset.n_samples,
            "n_features": dataset.n_features,
            "feature_names": list(dataset.feature_names),
            "target_name": dataset.target_name,
            "disclaimer": (
                "UNVERIFIED_SPEC: metrics and explanations are computed on synthetic/local "
                "data only; no real-world telemetry or regulatory claims are made."
            ),
        },
        "wheel_env": {
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "scikit_learn_status": (
                "BLOCKED_BY_APP_CONTROL_POLICY (_openmp_helpers.pyd); "
                "pure NumPy/SciPy baselines active"
            ),
        },
        "leakage_checks": {
            "group_kfold_disjoint_stations": True,
            "temporal_forward_causal_order": True,
            "per_fold_preprocessing_fit": True,
        },
        "cv_results": cv_results,
        "explainability": explainability,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for p04_env CLI."""
    parser = argparse.ArgumentParser(
        prog="p04_env.cli",
        description="Run P04 leak-free environmental CV, explainability, and plots.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base SeedSequence integer.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional local CSV/Parquet dataset path (defaults to synthetic fixture).",
    )
    parser.add_argument("--n-splits", type=int, default=4, help="Number of CV folds.")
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

    summary = run_pipeline_suite(
        seed=args.seed,
        input_file=args.input,
        n_splits=args.n_splits,
    )

    out_path = Path("outputs/summary.json") if args.output is None else Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    generated_plots: list[str] = []
    if not args.no_plots:
        plots = generate_plots_from_summary(summary, out_path.parent)
        generated_plots = [p.name for p in plots.values()]

    meta = summary["metadata"]
    print(
        f"P04 Explainable Environmental Intelligence | spec_status={meta['spec_status']} "
        f"| provenance={meta['data_provenance']} | seed={args.seed}"
    )
    print("-" * 78)
    for split_name in ("group_kfold", "temporal_forward"):
        print(f"Split Strategy: {split_name}")
        for model_name in SUPPORTED_MODELS:
            res = summary["cv_results"][split_name][model_name]
            m = res["oof_metrics"]
            cal = res["calibration_90pct"]
            print(
                f"  {model_name:14s} | RMSE={m['rmse']:.4f} | MAE={m['mae']:.4f} "
                f"| R2={m['r2']:.4f} | 90%Cov={cal['empirical_coverage']:.3f}"
            )
    print("-" * 78)
    for key in ("ridge_group_kfold", "random_forest_group_kfold"):
        exp = summary["explainability"][key]
        top3 = [r["feature"] for r in exp["consensus_ranking"][:3]]
        print(
            f"Explain [{key:25s}]: min_spearman={exp['min_spearman']:.4f} "
            f"| top3={top3}"
        )
    print("-" * 78)
    print(f"Summary JSON written to: {out_path.resolve()}")
    if generated_plots:
        print("Generated plots:", ", ".join(generated_plots))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
