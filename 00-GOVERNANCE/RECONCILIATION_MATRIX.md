# VITMAS Engineering Lab — Reconciliation Matrix (P01–P04)

- **Date**: 2026-12-22
- **Workspace**: `C:\Users\saket\VITMAS-Engineering-Lab`
- **Reconciliation Scope**: Read-only reconciliation of P01–P04 against `01-SOURCE-OF-TRUTH/` and `00-GOVERNANCE/SOURCE_MANIFEST.md` without modifying working source, tests, or `outputs/summary.json`.

---

## 1. Source-of-Truth Verification

| Field | Value |
| :--- | :--- |
| **Directory Checked** | `01-SOURCE-OF-TRUTH/` |
| **Files Found** | `0` (`EMPTY`) |
| **PDF Filename(s)** | `NONE` |
| **Byte Size** | `N/A` |
| **SHA-256 (`SOURCE_MANIFEST.md`)** | `N/A` (`00-GOVERNANCE/SOURCE_MANIFEST.md` records `01-SOURCE-OF-TRUTH/: Empty`) |
| **Verification Status** | **BLOCKED (`NO_PDF_OR_DATASET_IN_01-SOURCE-OF-TRUTH`)** |

- **P01 Basis**: Built against the authoritative Task 1 specification pasted in the user prompt and archived in `03-AGENT-REPORTS/p01-task1-extract.md`; PDF file hash on disk remains unverified (`CONDITIONAL_PASS`).
- **P02–P04 Basis**: Built as reproducible numerical/ML baselines under explicit `UNVERIFIED_SPEC` status (`03-AGENT-REPORTS/p02-task-extract.md`, `p03-task-extract.md`, `p04-task-extract.md`); full VITMAS PDF compliance is not claimed.

---

## 2. Requirement-by-Requirement Mapping (P01–P04)

### P01: Probability Simulation Laboratory (`02-PROJECTS/p01-probability-sim/`) — `CONDITIONAL_PASS` (`22/22` pytest)

| Category | Requirement / Item | Verified Evidence Paths |
| :--- | :--- | :--- |
| **(a) Verified Compliance** | Four core simulations (Coin/Dice, Birthday `1..80`, Monte Carlo $\pi$, Monty Hall) + optional Gambler's Ruin; `SeedSequence` child seeds; exact theoretical baselines (`0.5`, `1/6`, $1-\prod (365-k)/365$, $\pi$, `1/3` vs `2/3`, Gambler's Ruin); 5 annotated PNGs visually inspected; `22/22` pytest passing. | `src/p01_sim/metrics.py`, `src/p01_sim/simulations.py`, `src/p01_sim/gamblers_ruin.py`, `src/p01_sim/plotting.py`, `src/p01_sim/cli.py`, `tests/test_simulations.py`, `tests/test_smoke.py`, `outputs/summary.json` (`8,925` B), `outputs/coin_dice_convergence.png`, `outputs/birthday_paradox.png`, `outputs/monte_carlo_pi.png`, `outputs/monty_hall.png`, `outputs/gamblers_ruin.png`, `README.md`, `03-AGENT-REPORTS/p01-audit-task1.md` |
| **(b) Partial Compliance** | `T1-R1..T1-R8` verified against user-pasted Task 1 spec (`03-AGENT-REPORTS/p01-task1-extract.md`) rather than an on-disk PDF file. | `00-GOVERNANCE/SOURCE_MANIFEST.md`, `03-AGENT-REPORTS/p01-task1-extract.md` |
| **(c) Missing Evidence / Unverified** | Official VITMAS Task 1 PDF filename, byte size, and SHA-256 hash on disk in `01-SOURCE-OF-TRUTH/`. | `01-SOURCE-OF-TRUTH/` (empty) |

### P02: Gradient Descent Laboratory (`02-PROJECTS/p02-gradient-descent/`) — `AUDITED_CONDITIONAL` (`31/31` pytest)

| Category | Requirement / Item | Verified Evidence Paths |
| :--- | :--- | :--- |
| **(a) Verified Compliance** | Differentiable objectives (`ConvexQuadraticObjective`, `LinearRegressionMSEObjective`, `RosenbrockObjective`); central finite-difference gradient checks (`PASS`, `max_abs <= 2.24e-08`); `Batch GD`, `SGD`, `Momentum`, `Adam` with trajectory logging; `SeedSequence` seeding; 2 annotated PNGs visually inspected; `31/31` pytest passing. | `src/p02_gd/objectives.py`, `src/p02_gd/optimizers.py`, `src/p02_gd/plotting.py`, `src/p02_gd/cli.py`, `tests/test_optimizers.py`, `tests/test_plotting.py`, `tests/test_smoke.py`, `outputs/summary.json` (`99,533` B), `outputs/convergence_curves.png`, `outputs/rosenbrock_trajectories.png`, `README.md`, `03-AGENT-REPORTS/p02-audit-final.md` |
| **(b) Partial Compliance** | Prompt-mandated Pass 1/2 baseline implemented with `UNVERIFIED_SPEC` preserved across JSON, plots, README, and audit reports. | `03-AGENT-REPORTS/p02-task-extract.md`, `03-AGENT-REPORTS/p02-audit-m1.md`, `03-AGENT-REPORTS/p02-audit-final.md` |
| **(c) Missing Evidence / Unverified** | Authoritative VITMAS P02 PDF/datasets, mandated objective functions/schedules, and rubric thresholds in `01-SOURCE-OF-TRUTH/`. | `01-SOURCE-OF-TRUTH/` (empty) |

### P03: Graph Algorithm Laboratory (`02-PROJECTS/p03-graph-algorithms/`) — `AUDITED_CONDITIONAL` (`32/32` pytest)

| Category | Requirement / Item | Verified Evidence Paths |
| :--- | :--- | :--- |
| **(a) Verified Compliance** | Validated directed/undirected weighted `Graph` (rejecting `NaN`/`inf`, out-of-range vertices, self-loops, duplicate edges); `Dijkstra`, `Bellman-Ford` (`NegativeCycleError`), `BFS`, `DFS`, `connected_components`, `Kruskal`, `Prim`; `8/8` oracle parity checks (`SciPy` & `brute_force_mst_weight`); `SeedSequence` generators; 2 annotated PNGs visually inspected; `32/32` pytest passing. | `src/p03_graph/graph.py`, `src/p03_graph/algorithms.py`, `src/p03_graph/plotting.py`, `src/p03_graph/cli.py`, `tests/test_algorithms.py`, `tests/test_plotting.py`, `tests/test_smoke.py`, `outputs/summary.json` (`13,363` B), `outputs/oracle_parity.png`, `outputs/runtime_scaling.png`, `README.md`, `03-AGENT-REPORTS/p03-audit-final.md` |
| **(b) Partial Compliance** | Prompt-mandated Pass 1/2 baseline implemented with `UNVERIFIED_SPEC` preserved across JSON, plots, README, and audit reports. | `03-AGENT-REPORTS/p03-task-extract.md`, `03-AGENT-REPORTS/p03-audit-m1.md`, `03-AGENT-REPORTS/p03-audit-final.md` |
| **(c) Missing Evidence / Unverified** | Authoritative VITMAS P03 PDF/graph datasets and any extra mandated algorithms (e.g., Floyd-Warshall, max-flow) in `01-SOURCE-OF-TRUTH/`. | `01-SOURCE-OF-TRUTH/` (empty) |

### P04: Explainable Environmental Intelligence (`02-PROJECTS/p04-env-intelligence/`) — `AUDITED_CONDITIONAL` (`11/11` pytest)

| Category | Requirement / Item | Verified Evidence Paths |
| :--- | :--- | :--- |
| **(a) Verified Compliance** | Schema-validated CSV/Parquet loader & `SeedSequence` synthetic generator; leak-free `group_kfold_splits` & `temporal_forward_splits` with runtime guards & preprocessing-isolation canary; pure NumPy/SciPy `LeakFreePipeline` (`dummy_mean`, `linear`, `ridge`, `random_forest`) + split-conformal 90% calibration; OOF permutation importance & 3-seed Spearman stability; 2 annotated PNGs visually inspected; `11/11` pytest passing. | `src/p04_env/data.py`, `src/p04_env/splits.py`, `src/p04_env/models.py`, `src/p04_env/explain.py`, `src/p04_env/plotting.py`, `src/p04_env/cli.py`, `tests/test_pipeline.py`, `tests/test_plotting.py`, `tests/test_smoke.py`, `outputs/summary.json` (`29,167` B), `outputs/model_comparison.png`, `outputs/explainability_stability.png`, `README.md`, `03-AGENT-REPORTS/p04-audit-final.md` |
| **(b) Partial Compliance** | Baseline ML pipeline verified on `SYNTHETIC_FIXTURE_ONLY` (`UNVERIFIED_SPEC` preserved); pure NumPy/SciPy baselines used because `scikit-learn` is blocked by Windows Application Control. | `03-AGENT-REPORTS/p04-task-extract.md`, `03-AGENT-REPORTS/p04-audit-m1.md`, `03-AGENT-REPORTS/p04-audit-final.md` |
| **(c) Missing Evidence / Unverified** | Authoritative VITMAS P04 PDF and real environmental telemetry dataset in `01-SOURCE-OF-TRUTH/`; real-world validation & regulatory calibration remain unverified. | `01-SOURCE-OF-TRUTH/` (empty) |

---

## 3. Mandatory Statistical & Convergence Disclosures (Unmasked)

1. **P01 (Monte Carlo $\pi$ Estimation)**:
   - At `N = 50,000`, `seed = 42` (`02-PROJECTS/p01-probability-sim/outputs/summary.json`), $\hat{\pi} = 3.151840$ vs. $\pi = 3.141593$, giving `absolute_error = 0.010247` (`relative_error = 0.003262`).
   - Theoretical standard error is $\text{SE} = \sqrt{\pi(4 - \pi) / N} = 4\sqrt{(\pi/4)(1 - \pi/4)/N} \approx 0.007344$, so the observed error is `~1.40 SE` (within normal $O(N^{-1/2})$ sampling fluctuation).

2. **P02 (Stopping Tolerance, `max_iters=500`, and `conv=False` Disclosure)**:
   - Stopping rule is `||g||_2 <= tol` with `tol = 1e-6` and `max_iters = 500` (`seed = 42`, `02-PROJECTS/p02-gradient-descent/outputs/summary.json`):
     - `convex_quadratic` ($\kappa=10$, $f^*=0$): `batch_gd` (`147` iters, `f_final=4.407657e-13`, `||g||=9.389e-07`, `conv=True`), `momentum` (`143` iters, `f_final=6.346974e-14`, `||g||=8.905e-07`, `conv=True`), `adam` (`290` iters, `f_final=5.554908e-16`, `||g||=1.010e-07`, `conv=True`), **`sgd` (`500` iters, `f_final=8.641105e-10`, `||g||=1.311e-04`, `conv=False`)**.
     - `linear_regression_mse` ($n=200, d=4, \lambda=0.01$): `batch_gd` (`63` iters, `f_final=2.030320e-02`, `||g||=8.788e-07`, `conv=True`), `momentum` (`122` iters, `f_final=2.030320e-02`, `||g||=6.047e-07`, `conv=True`), `adam` (`264` iters, `f_final=2.030320e-02`, `||g||=8.545e-07`, `conv=True`), **`sgd` (`500` iters, `f_final=2.032391e-02`, `||g||=6.650e-03`, `conv=False`)**.
     - `rosenbrock` ($d=2, a=1, b=100$): **`batch_gd` (`f_final=2.284947e+00`, `||g||=2.114e+00`, `conv=False`), `sgd` (`f_final=2.688780e+00`, `||g||=2.021e+00`, `conv=False`), `momentum` (`f_final=1.295374e-02`, `||g||=1.117e-01`, `conv=False`), `adam` (`f_final=1.528117e-01`, `||g||=5.298e-01`, `conv=False`)**.
   - **Disclosure**: `conv=False` (`stop_reason="max_iters"`) is **not** convergence. `sgd` hits a stochastic/minibatch gradient-noise variance floor above `tol=1e-6`, and first-order methods on `rosenbrock` have not satisfied `||g|| <= 1e-6` within 500 iterations due to narrow curved-valley ill-conditioning.

3. **P03 (Empirical Wall-Clock Scaling Caveat)**:
   - Scaling measurements in `02-PROJECTS/p03-graph-algorithms/outputs/runtime_scaling.png` (`V = 10..100`, `E = 21..1774`, `p = 0.35`, median of 3 runs on Python 3.14; at `V=100`: Dijkstra `0.656 ms`, Prim `0.742 ms`, Kruskal `1.773 ms`, Bellman-Ford `1.813 ms`) are **empirical wall-clock measurements** on this host and are not asymptotic complexity proofs.

4. **P04 (Synthetic Provenance, Conformal Under-Coverage, AppControl Block, Real-Data Gap)**:
   - **Provenance**: `SYNTHETIC_FIXTURE_ONLY` (`360` rows across `8` synthetic stations $\times$ `45` steps); no real-world telemetry or regulatory claims are made.
   - **90% Split-Conformal Under-Coverage**: Empirical coverage lands at `0.778–0.808` (`group_kfold`) and `0.812–0.851` (`temporal_forward`) vs. `0.90` nominal target due to station/seasonal non-exchangeability and `_split_conformal_halfwidth` using a contiguous tail-20% calibration slice (`1` unseen station + `9` rows of a training station in `group_kfold`, early-time small `n_cal` in `temporal_forward`). Left unmasked.
   - **Windows App Control Block**: `scikit-learn 1.10.0` (`_openmp_helpers.pyd`) is blocked by Windows Application Control and excluded from `.venv`; pure NumPy (`2.5.5`) / SciPy (`1.18.1`) baselines are active.
   - **Real-Data Gap**: Local CSV/Parquet validation against official VITMAS environmental data has not yet been run because `01-SOURCE-OF-TRUTH/` is empty.

---

## 4. Minimum-Change Delta List Per Lab

| Lab | Minimum-Change Delta for Rubric Parity |
| :--- | :--- |
| **P01** | **None unless PDF mandates** (copy official Task 1 PDF into `01-SOURCE-OF-TRUTH/` and record filename/bytes/SHA-256 in `00-GOVERNANCE/SOURCE_MANIFEST.md`). |
| **P02** | **None unless PDF mandates** (upon receiving P02 PDF, verify whether any additional objective functions, LR schedules, or higher `max_iters` for Rosenbrock/SGD convergence are required). |
| **P03** | **None unless PDF mandates** (upon receiving P03 PDF/dataset, run algorithms on the official graph file and verify whether extra algorithms such as Floyd-Warshall or max-flow are required). |
| **P04** | **None unless PDF mandates** — once the official P04 dataset/PDF is placed in `01-SOURCE-OF-TRUTH/`: (1) run `python -m p04_env.cli --input <dataset_path>` to replace `SYNTHETIC_FIXTURE_ONLY`, and (2) update `_split_conformal_halfwidth` to group-stratified calibration **only if** the P04 rubric mandates $\ge 90\%$ grouped empirical coverage. |
