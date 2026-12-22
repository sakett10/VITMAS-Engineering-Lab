# P02 Task Specification Extract

- **Project**: P02 — Gradient Descent Laboratory (`02-PROJECTS/p02-gradient-descent/`)
- **Spec Status**: `UNVERIFIED_SPEC`
- **Source Check**: `03-AGENT-REPORTS/p02-task-extract.md` was absent and `01-SOURCE-OF-TRUTH/` contains no PDF or dataset files. Full VITMAS assignment sign-off cannot be claimed until the authoritative P02 PDF/dataset is provided.

## Pass 1 Baseline Requirements (Prompt-Mandated)

| ID | Requirement | Pass 1 Baseline Scope |
| :--- | :--- | :--- |
| `P02-B1` | Numerical objectives | Implement differentiable benchmark objectives (`ConvexQuadraticObjective`, `LinearRegressionMSEObjective`, `RosenbrockObjective`) with exact analytic gradients and stochastic/minibatch gradient interfaces. |
| `P02-B2` | Finite-difference gradient check | Implement central finite-difference gradient verification helper (`central_difference_grad`, `check_gradient`) to validate analytic gradients. |
| `P02-B3` | Optimization algorithms | Implement Batch GD, SGD, Momentum GD (classical & Nesterov), and Adam with full trajectory logging (`losses`, `grad_norms`, `path`). |
| `P02-B4` | Reproducible seeding | Seed all stochastic/SGD and synthetic data paths via `numpy.random.SeedSequence` with explicit child seeds. |
| `P02-B5` | Deterministic CLI JSON summary | Implement `p02_gd.cli` writing deterministic JSON trajectory summaries (`outputs/summary.json`) tagged with `spec_status: "UNVERIFIED_SPEC"`. |
| `P02-B6` | Automated `pytest` suite | Pass `python -m pytest -v` with 0 failures, 0 skips, 0 xfails covering gradient checks, convex quadratic convergence, determinism, invalid inputs, and CLI JSON output. |

## Spec Gaps for Pass 2

- Authoritative VITMAS P02 PDF/prompt objective functions or real datasets (if any beyond synthetic quadratic / linear regression / Rosenbrock).
- Mandated learning-rate schedules, hyperparameter sweeps, or stopping criteria required by the assignment rubric.
- Required Matplotlib visualizations/plots (if any) and report/interpretation questions.
- Specific Pass 2 acceptance thresholds or brownie-point extensions.
