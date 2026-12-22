# VITMAS Engineering Lab — Submission Checklist

- **Date**: 2026-12-22
- **Workspace**: `C:\Users\saket\VITMAS-Engineering-Lab`
- **Overall Status**: **READY_FOR_SUBMISSION_WITH_CAVEATS**
- **Total Verified Tests**: `96` (`22` P01 + `31` P02 + `32` P03 + `11` P04; all 4 suites collected cleanly with `EXIT=0`)
- **Total Verified Artifacts**: `4/4` valid `summary.json` files + `11/11` valid non-empty PNGs (`\x89PNG\r\n\x1a\n` header verified)

---

## 1. Cross-Lab Verified Artifact Table

| Project | Directory | Registry Status | Milestone | Pytest Count | `outputs/summary.json` | `outputs/*.png` | Audit Report | Key Caveats |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **P01** | `02-PROJECTS/p01-probability-sim` | `CONDITIONAL_PASS` | `Task1-50k-s42` | `22/22` | `summary.json` (`8,925` B) | `birthday_paradox.png` (`110,932` B), `coin_dice_convergence.png` (`142,359` B), `gamblers_ruin.png` (`258,912` B), `monte_carlo_pi.png` (`389,260` B), `monty_hall.png` (`153,343` B) | `03-AGENT-REPORTS/p01-audit-task1.md` | Task 1 spec supplied via prompt; `01-SOURCE-OF-TRUTH/` PDF hash unverified; $\hat{\pi}$ error `0.010247` (~1.4 SE at $N=50{,}000$). |
| **P02** | `02-PROJECTS/p02-gradient-descent` | `AUDITED_CONDITIONAL` | `M2-pass2-plots` | `31/31` | `summary.json` (`99,533` B, `UNVERIFIED_SPEC`) | `convergence_curves.png` (`251,304` B), `rosenbrock_trajectories.png` (`192,013` B) | `03-AGENT-REPORTS/p02-audit-final.md` | `UNVERIFIED_SPEC` (no P02 PDF/dataset in `01-SOURCE-OF-TRUTH/`); `sgd` `conv=False` at `max_iters=500` (variance floor), Rosenbrock `conv=False` (valley ill-conditioning). |
| **P03** | `02-PROJECTS/p03-graph-algorithms` | `AUDITED_CONDITIONAL` | `M2-pass2-plots` | `32/32` | `summary.json` (`13,363` B, `UNVERIFIED_SPEC`) | `oracle_parity.png` (`124,020` B), `runtime_scaling.png` (`204,376` B) | `03-AGENT-REPORTS/p03-audit-final.md` | `UNVERIFIED_SPEC` (no P03 PDF/dataset in `01-SOURCE-OF-TRUTH/`); runtime scaling is empirical wall-clock median on Python 3.14, not an asymptotic proof. |
| **P04** | `02-PROJECTS/p04-env-intelligence` | `AUDITED_CONDITIONAL` | `M2-pass2-plots` | `11/11` | `summary.json` (`29,167` B, `UNVERIFIED_SPEC`) | `explainability_stability.png` (`142,693` B), `model_comparison.png` (`114,597` B) | `03-AGENT-REPORTS/p04-audit-final.md` | `UNVERIFIED_SPEC` & `SYNTHETIC_FIXTURE_ONLY`; `scikit-learn` excluded (Windows App Control blocks `_openmp_helpers.pyd`); 90% conformal coverage lands at `0.778–0.851` (diagnosed unmasked). |

---

## 2. Environment & Workspace Hygiene

- **Python Virtual Environment**: `C:\Users\saket\VITMAS-Engineering-Lab\.venv` (Python `3.14.7`, `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`, `pytest 9.2.0`).
- **Editable Installs**: All 4 packages (`p01-probability-sim 0.1.0`, `p02-gradient-descent 0.1.0`, `p03-graph-algorithms 0.1.0`, `p04-env-intelligence 0.1.0`) are installed cleanly in editable mode. `scikit-learn` is absent.
- **Git Status**: `git status --short` exited with code `128` (`fatal: not a git repository (or any of the parent directories): .git`). No `.git` repository is initialized in the workspace.

---

## 3. Remaining Source-of-Truth Blockers Before Upload

1. **`01-SOURCE-OF-TRUTH/` is empty**: No authoritative VITMAS PDFs or real datasets are present on disk.
   - **P01**: PDF hash/rubric check remains unverified on disk.
   - **P02–P04**: `UNVERIFIED_SPEC` remains active until official PDFs/datasets are supplied and validated against each project's `outputs/` and `README.md`.
2. **P04 Real Telemetry**: All P04 metrics and explanations are from `SYNTHETIC_FIXTURE_ONLY`; real-world environmental data must be supplied via `--input <csv|parquet>` before making domain or regulatory claims.
3. **Git Versioning**: Initialize git and commit a clean tag/branch if version-controlled submission is required.

---

## 4. Read-Only Verification Commands Executed

- `pytest --collect-only -q` in each of P01 (`22 tests collected`, `EXIT=0`), P02 (`31 tests collected`, `EXIT=0`), P03 (`32 tests collected`, `EXIT=0`), and P04 (`11 tests collected`, `EXIT=0`).
- JSON parsing (`json.loads`) on all 4 `outputs/summary.json` files (`JSON_OK`) and PNG magic-byte + file-size verification on all 11 `outputs/*.png` files (`PNG_OK=True`).
- `pip list` confirming `.venv` package state and absence of `scikit-learn`.
