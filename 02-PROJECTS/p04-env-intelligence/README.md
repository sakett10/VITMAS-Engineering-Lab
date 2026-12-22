# P04: Explainable Environmental Intelligence

- **Spec Status**: `UNVERIFIED_SPEC` (see [p04-task-extract.md](../../03-AGENT-REPORTS/p04-task-extract.md); `01-SOURCE-OF-TRUTH/` has no P04 PDF or dataset yet).
- **Data Provenance**: `SYNTHETIC_FIXTURE_ONLY` (no real-world telemetry or regulatory claims are made from synthetic baseline outputs).
- **Current Milestone**: Pass 2 Complete — **AUDITED_CONDITIONAL** (see [p04-audit-final.md](../../03-AGENT-REPORTS/p04-audit-final.md)).

## Wheel & Environment Notes (Python 3.14)

- `scikit_learn-1.10.0-cp314-cp314-win_amd64.whl` is blocked at import time by Windows Application Control (`ImportError: DLL load failed while importing _openmp_helpers: An Application Control policy has blocked this file`).
- `scikit-learn` is kept out of `.venv`; all preprocessing and models (`MedianImputer`, `StandardScaler`, `DummyMeanRegressor`, `LinearRegressor`, `RidgeRegressor`, `RandomForestRegressor`, `LeakFreePipeline`) run cleanly in pure NumPy (`2.5.5`), SciPy (`1.18.1`), and Matplotlib (`3.11.2`).

## Setup & Execution

From `02-PROJECTS/p04-env-intelligence/` with the workspace `.venv` active:

```powershell
..\..\.venv\Scripts\Activate.ps1
python -m pip install --no-deps -e .
python -m p04_env.cli --seed 42 --output outputs/summary.json
python -m pytest -v
```

To regenerate plots strictly from an existing `outputs/summary.json`:

```powershell
python -m p04_env.cli --from-summary outputs/summary.json
```

## Architecture

- [`src/p04_env/data.py`](src/p04_env/data.py): Schema-validated CSV/Parquet loader (`EnvironmentalSchema`, `EnvironmentalDataset`, `load_environmental_csv`, `load_environmental_file`) and `SeedSequence`-backed `generate_synthetic_env_dataset`.
- [`src/p04_env/splits.py`](src/p04_env/splits.py): `group_kfold_splits` and `temporal_forward_splits` with runtime leakage assertions (`assert_no_index_overlap`, `assert_no_group_leakage`, `assert_no_temporal_leakage`).
- [`src/p04_env/models.py`](src/p04_env/models.py): Per-fold `LeakFreePipeline`, `evaluate_oof_cv`, and split-conformal 90% calibration.
- [`src/p04_env/explain.py`](src/p04_env/explain.py): Held-out OOF permutation importance, intrinsic importances, and multi-seed Spearman / top-k Jaccard stability (`evaluate_explanation_stability`).
- [`src/p04_env/plotting.py`](src/p04_env/plotting.py): Headless Matplotlib (`Agg`) visualisations (`plot_model_comparison`, `plot_explainability_stability`).
- [`src/p04_env/cli.py`](src/p04_env/cli.py): Deterministic CLI runner writing `outputs/summary.json` (`allow_nan=False`) and PNG figures.
- [`tests/test_pipeline.py`](tests/test_pipeline.py) & [`tests/test_plotting.py`](tests/test_plotting.py): Automated `pytest` suite (`11` tests total including [`tests/test_smoke.py`](tests/test_smoke.py)).

## Pass 2 Results (`seed=42`, `SYNTHETIC_FIXTURE_ONLY`)

From [`outputs/summary.json`](outputs/summary.json):

| Split Strategy | Model | OOF RMSE | OOF MAE | OOF $R^2$ | 90% Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `group_kfold` | `dummy_mean` | `9.0666` | `7.0251` | `-0.2085` | `0.808` |
| `group_kfold` | `linear` | `2.2699` | `1.7398` | `0.9243` | `0.797` |
| `group_kfold` | `ridge` | `2.2760` | `1.7421` | `0.9238` | `0.794` |
| `group_kfold` | `random_forest` | `5.4374` | `3.7663` | `0.5653` | `0.778` |
| `temporal_forward` | `dummy_mean` | `8.4208` | `6.6546` | `-0.0049` | `0.812` |
| `temporal_forward` | `linear` | `1.9304` | `1.5301` | `0.9472` | `0.840` |
| `temporal_forward` | `ridge` | `1.9267` | `1.5230` | `0.9474` | `0.851` |
| `temporal_forward` | `random_forest` | `4.1572` | `3.0962` | `0.7551` | `0.830` |

- **OOF Explainability Stability (`group_kfold`, 3 seeds)**:
  - `ridge`: `min_spearman = 1.0000`, top-3 = `['no2_ppb', 'wind_speed_ms', 'rel_humidity_pct']`.
  - `random_forest`: `min_spearman = 0.9429`, top-3 = `['no2_ppb', 'wind_speed_ms', 'rel_humidity_pct']`.

### Visualisations

- Model performance & conformal calibration: [`outputs/model_comparison.png`](outputs/model_comparison.png)
- OOF explainability & multi-seed stability: [`outputs/explainability_stability.png`](outputs/explainability_stability.png)

## 90% Conformal Under-Coverage Diagnosis (~0.78–0.85 vs. 0.90 Target)

Empirical 90% split-conformal coverage is intentionally reported unmasked (`0.778–0.808` under `group_kfold`, `0.812–0.851` under `temporal_forward`) rather than tuned away. Three structural factors explain the gap:

1. **Non-exchangeability across stations & seasons**: Split-conformal guarantees ($\ge 90\%$) require exchangeability between calibration and test points. The synthetic fixture (`8` stations $\times$ `45` steps, ordered by station) includes station-level offsets (`N(0, 1.5)` plus `3 * offset` in `no2_ppb`) and seasonal periodicity.
2. **Contiguous tail-20% calibration slice in `_split_conformal_halfwidth`**: In `group_kfold` (`n_train = 270`), taking `x_train[216:]` (`54` rows) calibrates on only `1` unseen station (`45` rows) plus `9` rows from a station already in `x_train[:216]`, underestimating cross-station residual variance when tested on `2` unseen held-out stations.
3. **Temporal & finite-sample effects**: In `temporal_forward`, `x_train[n_fit:]` slices stations at earlier timestamps rather than a true future-time calibration block, and early folds have small calibration sets (`n_cal = 15` in fold 0). Refitting the final pipeline on 100% of `x_train` after estimating `half_w` on 80% and `np.quantile` linear interpolation also introduce minor finite-sample differences.
