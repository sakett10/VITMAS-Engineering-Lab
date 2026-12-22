# P04 Pass 1 Audit Report (M1)

- **Project**: P04 — Explainable Environmental Intelligence (`02-PROJECTS/p04-env-intelligence/`)
- **Date**: 2026-12-22
- **Spec Status**: `UNVERIFIED_SPEC` (see `03-AGENT-REPORTS/p04-task-extract.md`; no PDF/dataset in `01-SOURCE-OF-TRUTH/`)
- **Data Provenance**: `SYNTHETIC_FIXTURE_ONLY` (no real-world telemetry or regulatory claims made)
- **Status**: **READY_FOR_PASS_2**

## 1. Wheel & Environment Notes
- `pip install --dry-run --only-binary=:all: scikit-learn` resolved `scikit_learn-1.10.0-cp314-cp314-win_amd64.whl`.
- After installing, `import sklearn` failed with `ImportError: DLL load failed while importing _openmp_helpers: An Application Control policy has blocked this file`.
- Per Section E, `scikit-learn` (and its unused dependencies) were uninstalled from `.venv`, and pure NumPy (`2.5.5`) / SciPy (`1.18.1`) baselines were implemented without breaking `.venv`.

## 2. Read-Only Code & Test Audit
- `src/p04_env/data.py`: Validates CSV/Parquet schemas, rejects `NaN`/`inf` targets and malformed rows, and provides `SeedSequence`-seeded synthetic fixture generation (`SYNTHETIC_FIXTURE_ONLY`).
- `src/p04_env/splits.py`: Enforces `assert_no_index_overlap`, `assert_no_group_leakage`, and `assert_no_temporal_leakage` (`max(train_t) < min(test_t)`) across `group_kfold_splits` and `temporal_forward_splits`.
- `src/p04_env/models.py`: Fits `MedianImputer`, `StandardScaler`, split-conformal 90% calibration, and estimators (`dummy_mean`, `linear`, `ridge`, `random_forest`) strictly inside each training fold.
- `src/p04_env/explain.py`: Computes held-out OOF permutation importance, intrinsic weights, and multi-seed Spearman / top-k Jaccard stability.
- `src/p04_env/cli.py`: Writes deterministic `outputs/summary.json` (`allow_nan=False`, `spec_status: "UNVERIFIED_SPEC"`).
- `tests/test_pipeline.py`: 4 comprehensive tests (+ 1 in `tests/test_smoke.py` = 5 total) verifying leakage guards, preprocessing isolation canary (test-fold `+1e6` perturbation leaves fitted scaler/imputer identical), schema rejection, OOF accuracy/calibration, explainability stability, and byte-identical CLI JSON output.

## 3. Exact Commands & Raw Output

From `C:\Users\saket\VITMAS-Engineering-Lab\02-PROJECTS\p04-env-intelligence` with `.venv` active:

### CLI Run
```powershell
python -m p04_env.cli --seed 42 --output outputs/summary.json
```

Raw stdout (exit code `0`):
```text
P04 Explainable Environmental Intelligence | spec_status=UNVERIFIED_SPEC | provenance=SYNTHETIC_FIXTURE_ONLY | seed=42
------------------------------------------------------------------------------
Split Strategy: group_kfold
  dummy_mean     | RMSE=9.0666 | MAE=7.0251 | R2=-0.2085 | 90%Cov=0.808
  linear         | RMSE=2.2699 | MAE=1.7398 | R2=0.9243 | 90%Cov=0.797
  ridge          | RMSE=2.2760 | MAE=1.7421 | R2=0.9238 | 90%Cov=0.794
  random_forest  | RMSE=5.4374 | MAE=3.7663 | R2=0.5653 | 90%Cov=0.778
Split Strategy: temporal_forward
  dummy_mean     | RMSE=8.4208 | MAE=6.6546 | R2=-0.0049 | 90%Cov=0.812
  linear         | RMSE=1.9304 | MAE=1.5301 | R2=0.9472 | 90%Cov=0.840
  ridge          | RMSE=1.9267 | MAE=1.5230 | R2=0.9474 | 90%Cov=0.851
  random_forest  | RMSE=4.1572 | MAE=3.0962 | R2=0.7551 | 90%Cov=0.830
------------------------------------------------------------------------------
Explain [ridge_group_kfold        ]: min_spearman=1.0000 | top3=['no2_ppb', 'wind_speed_ms', 'rel_humidity_pct']
Explain [random_forest_group_kfold]: min_spearman=0.9429 | top3=['no2_ppb', 'wind_speed_ms', 'rel_humidity_pct']
------------------------------------------------------------------------------
Summary JSON written to: C:\Users\saket\VITMAS-Engineering-Lab\02-PROJECTS\p04-env-intelligence\outputs\summary.json
```

### Pytest Suite
```powershell
python -m pytest -v
```

Raw stdout (exit code `0`):
```text
============================= test session starts =============================
platform win32 -- Python 3.14.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\saket\VITMAS-Engineering-Lab\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\saket\VITMAS-Engineering-Lab\02-PROJECTS\p04-env-intelligence
configfile: pyproject.toml
testpaths: tests
collecting ... collected 5 items

tests/test_pipeline.py::test_leakage_guards_and_preprocessing_isolation PASSED [ 20%]
tests/test_pipeline.py::test_schema_validation_and_csv_roundtrip PASSED  [ 40%]
tests/test_pipeline.py::test_models_calibration_and_explainability_stability PASSED [ 60%]
tests/test_pipeline.py::test_determinism_and_cli_json_output PASSED      [ 80%]
tests/test_smoke.py::test_package_importable PASSED                      [100%]

============================== 5 passed in 7.87s ==============================
```

## 4. Spec Gaps (Deferred to Pass 2)
- Authoritative VITMAS P04 PDF and real environmental dataset are not yet in `01-SOURCE-OF-TRUTH/`.
- Pass 2 must validate real dataset schema/units, any required domain features or models, and Matplotlib explainability/calibration plots.

## 5. Scope Check
- `02-PROJECTS/p01-probability-sim`, `02-PROJECTS/p02-gradient-descent`, `02-PROJECTS/p03-graph-algorithms`, `00-GOVERNANCE/SOURCE_MANIFEST.md`, and `04-SUBMISSION/` were not modified.
