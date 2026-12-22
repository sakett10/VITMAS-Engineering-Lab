# P02: Gradient Descent Laboratory

- **Spec Status**: `UNVERIFIED_SPEC` (see [p02-task-extract.md](../../03-AGENT-REPORTS/p02-task-extract.md); `01-SOURCE-OF-TRUTH/` has no P02 PDF or dataset yet, so full VITMAS assignment sign-off is not claimed).
- **Current Milestone**: Pass 2 Complete — **AUDITED_CONDITIONAL** (see [p02-audit-final.md](../../03-AGENT-REPORTS/p02-audit-final.md)).

## Setup & Execution

From `02-PROJECTS/p02-gradient-descent/` with the workspace `.venv` active:

```powershell
..\..\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m p02_gd.cli --seed 42 --max-iters 500 --output outputs/summary.json
python -m pytest -v
```

To regenerate plots strictly from an existing `outputs/summary.json` without re-running optimizers:

```powershell
python -m p02_gd.cli --from-summary outputs/summary.json
```

## Architecture

- [`src/p02_gd/objectives.py`](src/p02_gd/objectives.py): `ConvexQuadraticObjective`, `LinearRegressionMSEObjective`, `RosenbrockObjective`, strict input validation, and central finite-difference gradient verification (`central_difference_grad`, `check_gradient`).
- [`src/p02_gd/optimizers.py`](src/p02_gd/optimizers.py): `SeedSequence` child-seed spawning (`spawn_optimizer_rngs`), `batch_gradient_descent`, `sgd`, `momentum_gd` (Polyak & Nesterov), `adam`, trajectory logging, and `run_benchmark_suite`.
- [`src/p02_gd/plotting.py`](src/p02_gd/plotting.py): Headless Matplotlib (`Agg`) visualisations (`plot_convergence_curves`, `plot_rosenbrock_trajectories`) rendered strictly from `outputs/summary.json`.
- [`src/p02_gd/cli.py`](src/p02_gd/cli.py): Deterministic CLI runner writing `outputs/summary.json` and PNG figures.
- [`tests/test_optimizers.py`](tests/test_optimizers.py) & [`tests/test_plotting.py`](tests/test_plotting.py): Automated `pytest` suite (`31` tests total including `tests/test_smoke.py`).

## Pass 2 Results (`seed=42`, `max_iters=500`, `tol=1e-6`)

All metrics below match [`outputs/summary.json`](outputs/summary.json) verbatim:

### Finite-Difference Gradient Checks

| Objective | Max Abs Error | Relative Error | Status |
| :--- | :---: | :---: | :---: |
| `convex_quadratic` | `1.59e-08` | `3.17e-10` | `PASS` |
| `linear_regression_mse` | `3.91e-10` | `2.47e-10` | `PASS` |
| `rosenbrock` | `2.24e-08` | `9.67e-11` | `PASS` |

### Optimizer Benchmarks

| Benchmark | Optimizer | Iterations | `f_final` | `\|\|g\|\|_final` | Converged (`\|\|g\|\| <= 1e-6`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `convex_quadratic` | `batch_gd` | `147` | `4.407657e-13` | `9.389e-07` | `True` |
| `convex_quadratic` | `sgd` | `500` | `8.641105e-10` | `1.311e-04` | `False` |
| `convex_quadratic` | `momentum` | `143` | `6.346974e-14` | `8.905e-07` | `True` |
| `convex_quadratic` | `adam` | `290` | `5.554908e-16` | `1.010e-07` | `True` |
| `linear_regression_mse` | `batch_gd` | `63` | `2.030320e-02` | `8.788e-07` | `True` |
| `linear_regression_mse` | `sgd` | `500` | `2.032391e-02` | `6.650e-03` | `False` |
| `linear_regression_mse` | `momentum` | `122` | `2.030320e-02` | `6.047e-07` | `True` |
| `linear_regression_mse` | `adam` | `264` | `2.030320e-02` | `8.545e-07` | `True` |
| `rosenbrock` | `batch_gd` | `500` | `2.284947e+00` | `2.114e+00` | `False` |
| `rosenbrock` | `sgd` | `500` | `2.688780e+00` | `2.021e+00` | `False` |
| `rosenbrock` | `momentum` | `500` | `1.295374e-02` | `1.117e-01` | `False` |
| `rosenbrock` | `adam` | `500` | `1.528117e-01` | `5.298e-01` | `False` |

### Visualisations

- Convergence curves: [`outputs/convergence_curves.png`](outputs/convergence_curves.png)
- Rosenbrock 2D contours & gradient-norm diagnostics: [`outputs/rosenbrock_trajectories.png`](outputs/rosenbrock_trajectories.png)

## Optimizer Trade-Offs & Ablation Notes

1. **Why `sgd` reports `conv=False` at `max_iters=500`**:
   - On `convex_quadratic` and `linear_regression_mse`, `sgd` rapidly descends into a neighborhood of the optimum (`f_final = 8.641105e-10` and `2.032391e-02`, respectively), but gradient noise (`noise_std=0.05` on quadratic, minibatch `batch_size=32` sampling variance on regression) combined with gentle inverse-time decay (`lr_decay=0.01` / `0.005`) leaves a persistent gradient-norm floor (`1.311e-04` and `6.650e-03`) above the strict deterministic stopping threshold `tol = 1e-6`.
2. **Rosenbrock Curved-Valley Behavior (`d=2, b=100`)**:
   - The Rosenbrock function features a narrow, curved parabolic valley ($x_2 = x_1^2$) with steep walls and a flat floor toward $(1, 1)$. Fixed-step `batch_gd` (`lr=0.001`) and `sgd` are step-size-limited by the steep transverse curvature, stalling near `f_final = 2.285` and `2.689`. `momentum` (`beta=0.85`) accumulates velocity along the valley floor (`f_final = 1.295e-02`, `||g|| = 1.117e-01`) and `adam` (`lr=0.05`) adapts per-coordinate steps (`f_final = 1.528e-01`), though neither reaches `tol = 1e-6` within `500` first-order iterations.
3. **Well-Conditioned vs. Ill-Conditioned Convex Problems**:
   - On `linear_regression_mse`, `batch_gd` converges in `63` iterations; on `convex_quadratic` ($\kappa = 10$), `momentum` (`143` iters) slightly edges out `batch_gd` (`147` iters), while `adam` (`290` iters) trades extra iterations for scale-invariance across coordinates.
