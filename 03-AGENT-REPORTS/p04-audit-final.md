# P04 Final Audit Report (Pass 2)

- **Project**: P04 — Explainable Environmental Intelligence (`02-PROJECTS/p04-env-intelligence/`)
- **Date**: 2026-12-22
- **Spec Status**: `UNVERIFIED_SPEC` (verified: `03-AGENT-REPORTS/p04-task-extract.md` remains `UNVERIFIED_SPEC` and `01-SOURCE-OF-TRUTH/` is empty)
- **Data Provenance**: `SYNTHETIC_FIXTURE_ONLY` (no real-world telemetry or regulatory claims made)
- **Status**: **AUDITED_CONDITIONAL**

## 1. P04 Deliverables (Freeze-Ready Scope)

- `02-PROJECTS/p04-env-intelligence/pyproject.toml`
- `02-PROJECTS/p04-env-intelligence/src/p04_env/__init__.py`
- `02-PROJECTS/p04-env-intelligence/src/p04_env/data.py`
- `02-PROJECTS/p04-env-intelligence/src/p04_env/splits.py`
- `02-PROJECTS/p04-env-intelligence/src/p04_env/models.py`
- `02-PROJECTS/p04-env-intelligence/src/p04_env/explain.py`
- `02-PROJECTS/p04-env-intelligence/src/p04_env/plotting.py`
- `02-PROJECTS/p04-env-intelligence/src/p04_env/cli.py`
- `02-PROJECTS/p04-env-intelligence/tests/test_smoke.py`
- `02-PROJECTS/p04-env-intelligence/tests/test_pipeline.py`
- `02-PROJECTS/p04-env-intelligence/tests/test_plotting.py`
- `02-PROJECTS/p04-env-intelligence/outputs/summary.json`
- `02-PROJECTS/p04-env-intelligence/outputs/model_comparison.png`
- `02-PROJECTS/p04-env-intelligence/outputs/explainability_stability.png`
- `02-PROJECTS/p04-env-intelligence/README.md`

## 2. Conformal Under-Coverage Diagnosis (Unmasked)
- Empirical 90% split-conformal coverage lands at `0.778–0.808` (`group_kfold`) and `0.812–0.851` (`temporal_forward`) vs. `0.90` nominal target.
- Root causes:
  1. **Non-exchangeability across stations & seasons**: Station-level offsets (`N(0, 1.5)` plus `3 * offset` in `no2_ppb`) and seasonal periodicity violate i.i.d. exchangeability.
  2. **Tail-20% calibration slice in `_split_conformal_halfwidth`**: In `group_kfold`, `x_train[216:]` (`54` rows) spans only `1` unseen station + `9` rows of a training station, underestimating cross-station variance on `2` held-out test stations.
  3. **Temporal & finite-sample effects**: In `temporal_forward`, `x_train[n_fit:]` slices stations at earlier timestamps rather than a future-time block, and early folds have small calibration sizes (`n_cal = 15`).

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
Generated plots: model_comparison.png, explainability_stability.png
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
collecting ... collected 11 items

tests/test_pipeline.py::test_leakage_guards_and_preprocessing_isolation PASSED [  9%]
tests/test_pipeline.py::test_schema_validation_and_csv_roundtrip PASSED  [ 18%]
tests/test_pipeline.py::test_models_calibration_and_explainability_stability PASSED [ 27%]
tests/test_pipeline.py::test_determinism_and_cli_json_output PASSED      [ 36%]
tests/test_pipeline.py::test_splitter_model_and_schema_boundary_errors PASSED [ 45%]
tests/test_pipeline.py::test_missing_feature_imputation_per_fold_is_leak_free PASSED [ 54%]
tests/test_pipeline.py::test_cli_local_csv_input_end_to_end PASSED       [ 63%]
tests/test_plotting.py::test_cli_generates_non_empty_pngs PASSED         [ 72%]
tests/test_plotting.py::test_no_plots_and_from_summary_flags PASSED      [ 81%]
tests/test_plotting.py::test_plotting_invalid_summary_raises_value_error PASSED [ 90%]
tests/test_smoke.py::test_package_importable PASSED                      [100%]

============================= 11 passed in 13.81s ==============================
```

## 4. Visual, Environment & Scope Verification
- `outputs/model_comparison.png` and `outputs/explainability_stability.png` are non-empty valid PNGs and passed visual inspection.
- `scikit-learn` remains absent from `.venv` due to Windows Application Control blocking `_openmp_helpers.pyd`.
- `02-PROJECTS/p01-probability-sim`, `02-PROJECTS/p02-gradient-descent`, `02-PROJECTS/p03-graph-algorithms`, `00-GOVERNANCE/SOURCE_MANIFEST.md`, and `04-SUBMISSION/` were not modified.
