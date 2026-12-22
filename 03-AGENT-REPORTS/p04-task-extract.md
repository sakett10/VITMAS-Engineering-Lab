# P04 Task Specification Extract

- **Project**: P04 — Explainable Environmental Intelligence (`02-PROJECTS/p04-env-intelligence/`)
- **Spec Status**: `UNVERIFIED_SPEC`
- **Source Check**: `03-AGENT-REPORTS/p04-task-extract.md` was absent and `01-SOURCE-OF-TRUTH/` contains no PDF or dataset files. All Pass 1 baseline runs use a deterministic synthetic fixture (`provenance = "SYNTHETIC_FIXTURE_ONLY"`); no real-world environmental or regulatory claims are made.
- **Python 3.14 Wheel / Import Check**: `scikit_learn-1.10.0-cp314-cp314-win_amd64.whl` downloaded cleanly, but `import sklearn` failed with `ImportError: DLL load failed while importing _openmp_helpers: An Application Control policy has blocked this file`. Per Section E, `scikit-learn` was uninstalled from `.venv` and P04 uses pure NumPy/SciPy baselines (`MedianImputer`, `StandardScaler`, `DummyMeanRegressor`, `LinearRegressor`, `RidgeRegressor`, `RandomForestRegressor`, `LeakFreePipeline`).

## Pass 1 Baseline Requirements (Prompt-Mandated)

| ID | Requirement | Pass 1 Baseline Scope |
| :--- | :--- | :--- |
| `P04-B1` | Schema-validated loader & synthetic fixture | `data.py` validates CSV/Parquet schemas, rejects `NaN`/`inf` targets and malformed inputs, and provides a `SeedSequence`-seeded synthetic fixture generator (`SYNTHETIC_FIXTURE_ONLY`). |
| `P04-B2` | Leak-free group & temporal splitters | `splits.py` implements `group_kfold_splits` and `temporal_forward_splits` with runtime assertions proving zero index overlap, zero station overlap, and strict `max(train_t) < min(test_t)`. |
| `P04-B3` | Leak-free baseline models & calibration | `models.py` implements per-fold `LeakFreePipeline([MedianImputer, StandardScaler, estimator])` fit strictly on `train_idx` for `dummy_mean`, `linear`, `ridge`, and `random_forest` using NumPy/SciPy, reporting OOF regression metrics and split-conformal 90% coverage. |
| `P04-B4` | OOF explainability & stability | `explain.py` computes held-out OOF permutation importance, intrinsic importances, and multi-seed Spearman / top-k Jaccard stability checks. |
| `P04-B5` | Deterministic CLI JSON summary | `cli.py` writes deterministic `outputs/summary.json` (`allow_nan=False`, `spec_status: "UNVERIFIED_SPEC"`). |
| `P04-B6` | Automated `pytest` suite | `tests/test_pipeline.py` passes with 0 failures, 0 skips, 0 xfails covering leakage canaries, schema rejection, determinism, and CLI JSON output. |

## Spec Gaps for Pass 2

- Authoritative VITMAS P04 PDF/prompt and real environmental dataset (CSV/Parquet schema, units, station metadata, and target variable).
- Any mandated domain-specific feature engineering, hyperparameter tuning, or regulatory/calibration thresholds.
- Required explainability/calibration plots (e.g., permutation importance bars, parity/residual/coverage plots) and interpretation questions.
