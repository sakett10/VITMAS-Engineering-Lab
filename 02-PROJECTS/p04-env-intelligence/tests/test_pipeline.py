"""Leakage, schema, model, explainability, and CLI tests for P04."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from p04_env.cli import main, run_pipeline_suite
from p04_env.data import (
    EnvironmentalDataset,
    EnvironmentalSchema,
    generate_synthetic_env_dataset,
    load_environmental_csv,
    load_environmental_file,
)
from p04_env.explain import evaluate_explanation_stability
from p04_env.models import evaluate_oof_cv
from p04_env.splits import (
    assert_no_group_leakage,
    assert_no_index_overlap,
    assert_no_temporal_leakage,
    group_kfold_splits,
    temporal_forward_splits,
)


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_leakage_guards_and_preprocessing_isolation() -> None:
    """Group/temporal splitters have zero leakage and preprocessing ignores test rows."""
    ds = generate_synthetic_env_dataset(n_stations=8, steps_per_station=40, seed=42)
    g_folds = group_kfold_splits(ds, n_splits=4)
    t_folds = temporal_forward_splits(ds, n_splits=4)

    for fold in g_folds:
        assert_no_group_leakage(ds.groups, fold.train_idx, fold.test_idx)
        assert set(ds.groups[fold.train_idx]).isdisjoint(set(ds.groups[fold.test_idx]))

    for fold in t_folds:
        assert_no_temporal_leakage(ds.timestamps, fold.train_idx, fold.test_idx)
        assert int(np.max(ds.timestamps[fold.train_idx])) < int(
            np.min(ds.timestamps[fold.test_idx])
        )

    # Explicit leakage assertions raise ValueError when violated
    with pytest.raises(ValueError, match="Group leakage"):
        assert_no_group_leakage(ds.groups, np.array([0, 1]), np.array([2]))  # same station
    with pytest.raises(ValueError, match="Temporal leakage"):
        assert_no_temporal_leakage(ds.timestamps, np.array([5]), np.array([3]))

    # Anti-leakage canary: extreme perturbation in test rows cannot change fitted scaler/imputer
    clean_res = evaluate_oof_cv(ds, g_folds, "ridge")
    corrupted_x = ds.features.copy()
    corrupted_x[g_folds[0].test_idx, 0] += 1e6
    corrupted_ds = EnvironmentalDataset(
        features=corrupted_x,
        target=ds.target,
        groups=ds.groups,
        timestamps=ds.timestamps,
        feature_names=ds.feature_names,
        target_name=ds.target_name,
        provenance=ds.provenance,
    )
    corrupted_res = evaluate_oof_cv(corrupted_ds, g_folds, "ridge")

    assert np.array_equal(
        clean_res.fitted_pipelines[0].named_steps["scaler"].mean_,
        corrupted_res.fitted_pipelines[0].named_steps["scaler"].mean_,
    )
    assert np.array_equal(
        clean_res.fitted_pipelines[0].named_steps["imputer"].statistics_,
        corrupted_res.fitted_pipelines[0].named_steps["imputer"].statistics_,
    )


def test_schema_validation_and_csv_roundtrip(tmp_path: Path) -> None:
    """Valid CSV loads cleanly; malformed schemas, NaNs, and infs raise ValueError."""
    ds = generate_synthetic_env_dataset(n_stations=4, steps_per_station=12, seed=7)
    sch = EnvironmentalSchema()
    header = [sch.group_col, sch.time_col, sch.target_col, *sch.feature_cols]
    rows = [
        [ds.groups[i], int(ds.timestamps[i]), float(ds.target[i]), *ds.features[i].tolist()]
        for i in range(ds.n_samples)
    ]
    good_csv = _write_csv(tmp_path / "good.csv", header, rows)
    loaded = load_environmental_file(good_csv)
    assert loaded.n_samples == ds.n_samples
    assert np.allclose(loaded.features, ds.features)
    assert np.allclose(loaded.target, ds.target)

    # Missing required column
    bad_col_csv = _write_csv(tmp_path / "bad_col.csv", header[:-1], [r[:-1] for r in rows])
    with pytest.raises(ValueError, match="missing required columns"):
        load_environmental_csv(bad_col_csv)

    # NaN in target
    bad_target_rows = [list(r) for r in rows]
    bad_target_rows[0][2] = "nan"
    bad_target_csv = _write_csv(tmp_path / "bad_target.csv", header, bad_target_rows)
    with pytest.raises(ValueError, match="Missing/NaN value"):
        load_environmental_csv(bad_target_csv)

    # NaN in feature when allow_feature_nans=False
    bad_feat_rows = [list(r) for r in rows]
    bad_feat_rows[0][3] = ""
    bad_feat_csv = _write_csv(tmp_path / "bad_feat.csv", header, bad_feat_rows)
    with pytest.raises(ValueError):
        load_environmental_csv(bad_feat_csv, allow_feature_nans=False)

    # Allowed NaN in feature is imputed per-fold cleanly
    loaded_nan = load_environmental_csv(bad_feat_csv, allow_feature_nans=True)
    assert math.isnan(float(loaded_nan.features[0, 0]))

    # Unsupported extension
    txt_file = tmp_path / "bad.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported dataset format"):
        load_environmental_file(txt_file)

    # Invalid generator inputs
    with pytest.raises(ValueError):
        generate_synthetic_env_dataset(n_stations=1)
    with pytest.raises(ValueError):
        generate_synthetic_env_dataset(seed=-1)
    with pytest.raises(ValueError):
        generate_synthetic_env_dataset(seed=True)  # type: ignore[arg-type]


def test_models_calibration_and_explainability_stability() -> None:
    """Models beat dummy baseline and OOF explanations rank true drivers over noise."""
    ds = generate_synthetic_env_dataset(n_stations=8, steps_per_station=45, seed=42)
    g_folds = group_kfold_splits(ds, n_splits=4)
    t_folds = temporal_forward_splits(ds, n_splits=4)

    for folds in (g_folds, t_folds):
        dummy_res = evaluate_oof_cv(ds, folds, "dummy_mean")
        for model_name in ("linear", "ridge", "random_forest"):
            res = evaluate_oof_cv(ds, folds, model_name, random_state=42)
            assert res.oof_metrics["rmse"] < dummy_res.oof_metrics["rmse"]
            assert res.oof_metrics["r2"] > 0.75
            cov = res.calibration["empirical_coverage"]
            assert 0.60 <= cov <= 1.0

    ridge_res = evaluate_oof_cv(ds, g_folds, "ridge")
    rf_res = evaluate_oof_cv(ds, g_folds, "random_forest", random_state=42)
    for res in (ridge_res, rf_res):
        stab = evaluate_explanation_stability(
            ds, g_folds, res.fitted_pipelines, seeds=(101, 202, 303), n_repeats=10, top_k=3
        )
        assert stab["min_spearman"] > 0.85
        ranking = [r["feature"] for r in stab["consensus_ranking"]]
        assert ranking.index("no2_ppb") < ranking.index("noise_feature")
        assert ranking.index("wind_speed_ms") < ranking.index("noise_feature")
        assert stab["intrinsic_importance"] is not None


def test_determinism_and_cli_json_output(tmp_path: Path) -> None:
    """Identical seeds yield byte-identical JSON; distinct seeds yield distinct outputs."""
    out_a = tmp_path / "run_a" / "summary.json"
    out_b = tmp_path / "run_b" / "summary.json"

    rc_a = main(["--seed", "42", "--output", str(out_a)])
    rc_b = main(["--seed", "42", "--output", str(out_b)])
    assert rc_a == 0
    assert rc_b == 0

    raw_a = out_a.read_text(encoding="utf-8")
    raw_b = out_b.read_text(encoding="utf-8")
    assert raw_a == raw_b

    payload = json.loads(raw_a)
    assert payload["metadata"]["spec_status"] == "UNVERIFIED_SPEC"
    assert payload["metadata"]["data_provenance"] == "SYNTHETIC_FIXTURE_ONLY"
    assert all(v is True for v in payload["leakage_checks"].values())

    other = run_pipeline_suite(seed=99)
    assert payload["metadata"]["child_seeds"] != other["metadata"]["child_seeds"]


def test_splitter_model_and_schema_boundary_errors() -> None:
    """Boundary violations in splitters, models, and dataset schema raise ValueError."""
    ds = generate_synthetic_env_dataset(n_stations=4, steps_per_station=10, seed=42)

    with pytest.raises(ValueError):
        group_kfold_splits(ds, n_splits=1)
    with pytest.raises(ValueError):
        group_kfold_splits(ds, n_splits=5)
    with pytest.raises(ValueError):
        temporal_forward_splits(ds, n_splits=10)
    with pytest.raises(ValueError, match="Index leakage"):
        assert_no_index_overlap(np.array([0, 1]), np.array([1, 2]))

    g_folds = group_kfold_splits(ds, n_splits=2)
    with pytest.raises(ValueError, match="Unsupported model_name"):
        evaluate_oof_cv(ds, g_folds, "unknown_model")
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_oof_cv(ds, [], "ridge")

    inf_x = ds.features.copy()
    inf_x[0, 0] = math.inf
    with pytest.raises(ValueError, match="inf"):
        EnvironmentalDataset(
            features=inf_x,
            target=ds.target,
            groups=ds.groups,
            timestamps=ds.timestamps,
            feature_names=ds.feature_names,
            target_name=ds.target_name,
            provenance=ds.provenance,
        )

    all_nan_x = ds.features.copy()
    all_nan_x[:, 0] = math.nan
    with pytest.raises(ValueError, match="all-NaN"):
        EnvironmentalDataset(
            features=all_nan_x,
            target=ds.target,
            groups=ds.groups,
            timestamps=ds.timestamps,
            feature_names=ds.feature_names,
            target_name=ds.target_name,
            provenance=ds.provenance,
            allow_feature_nans=True,
        )

    with pytest.raises(ValueError):
        generate_synthetic_env_dataset(missing_rate=0.5)


def test_missing_feature_imputation_per_fold_is_leak_free() -> None:
    """Per-fold MedianImputer handles missing features without leaking test values."""
    ds = generate_synthetic_env_dataset(
        n_stations=8, steps_per_station=45, seed=42, missing_rate=0.08
    )
    g_folds = group_kfold_splits(ds, n_splits=4)
    res = evaluate_oof_cv(ds, g_folds, "ridge")
    assert math.isfinite(res.oof_metrics["rmse"])
    assert res.oof_metrics["r2"] > 0.80

    # Mutating a non-NaN feature in fold 0 test set must not affect train imputer statistics
    mut_x = ds.features.copy()
    test_idx0 = g_folds[0].test_idx[0]
    mut_x[test_idx0, 1] = 1e6
    mut_ds = EnvironmentalDataset(
        features=mut_x,
        target=ds.target,
        groups=ds.groups,
        timestamps=ds.timestamps,
        feature_names=ds.feature_names,
        target_name=ds.target_name,
        provenance=ds.provenance,
        allow_feature_nans=True,
    )
    mut_res = evaluate_oof_cv(mut_ds, g_folds, "ridge")
    assert np.array_equal(
        res.fitted_pipelines[0].named_steps["imputer"].statistics_,
        mut_res.fitted_pipelines[0].named_steps["imputer"].statistics_,
    )


def test_cli_local_csv_input_end_to_end(tmp_path: Path) -> None:
    """CLI accepts a local validated CSV via --input and records LOCAL_CSV provenance."""
    ds = generate_synthetic_env_dataset(n_stations=4, steps_per_station=15, seed=19)
    sch = EnvironmentalSchema()
    header = [sch.group_col, sch.time_col, sch.target_col, *sch.feature_cols]
    rows = [
        [ds.groups[i], int(ds.timestamps[i]), float(ds.target[i]), *ds.features[i].tolist()]
        for i in range(ds.n_samples)
    ]
    csv_path = _write_csv(tmp_path / "local_sample.csv", header, rows)
    out_json = tmp_path / "local_summary.json"

    rc = main(
        [
            "--input",
            str(csv_path),
            "--n-splits",
            "4",
            "--output",
            str(out_json),
            "--no-plots",
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["metadata"]["data_provenance"] == "LOCAL_CSV:local_sample.csv"
    assert payload["metadata"]["n_samples"] == ds.n_samples
