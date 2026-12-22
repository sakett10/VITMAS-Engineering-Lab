# P01 Task 1 Audit Report

- **Project**: P01 (`02-PROJECTS/p01-probability-sim/`)
- **Date**: 2026-12-22
- **Status**: **READY FOR AUDIT**

## 1. Traceability Matrix

| Req ID | Requirement | Implementation & Evidence | Status |
| :--- | :--- | :--- | :--- |
| `T1-R1` | Four core simulations | Implemented in `src/p01_sim/simulations.py` (`simulate_coin_and_dice`, `simulate_birthday_problem`, `simulate_monte_carlo_pi`, `simulate_monty_hall`). | PASS |
| `T1-R2` | Reproducible RNG | `spawn_simulation_rngs` in `src/p01_sim/simulations.py` uses `numpy.random.SeedSequence(seed).spawn(...)` and records child seeds in `outputs/summary.json`. Verified by `test_determinism_identical_and_distinct_seeds`. | PASS |
| `T1-R3` | Exact theoretical formulas | `src/p01_sim/metrics.py` computes `0.5`, `1/6`, `1 - prod((365-k)/365)` for `n=1..80`, `math.pi`, Monty Hall `1/3` vs `2/3`, and Gambler's Ruin exact formulas. Verified by `test_exact_theoretical_formulas`. | PASS |
| `T1-R4` | Annotated Matplotlib PNGs | `src/p01_sim/plotting.py` generates 5 annotated PNGs (`coin_dice_convergence.png`, `birthday_paradox.png`, `monte_carlo_pi.png`, `monty_hall.png`, `gamblers_ruin.png`) with titles, axis labels, and text annotations. Visually inspected. | PASS |
| `T1-R5` | `outputs/summary.json` & `README.md` | `outputs/summary.json` generated from real 50,000-trial run (`seed=42`); `README.md` metrics match `outputs/summary.json` verbatim. | PASS |
| `T1-R6` | Optional Gambler's Ruin | Implemented in `src/p01_sim/gamblers_ruin.py` with `plot_gamblers_ruin` and `test_gamblers_ruin_matches_theory`. | PASS |
| `T1-R7` | Packaging & dependencies | `pyproject.toml` declares `numpy>=1.26`, `scipy>=1.11`, `matplotlib>=3.8`, and `dev = ["pytest>=8.0"]`; editable install succeeded in `.venv`. | PASS |
| `T1-R8` | `pytest` verification | `python -m pytest -v` passed `22/22` tests (0 failures, 0 skips, 0 xfails). | PASS |

## 2. Raw Verification Output

### Command 1: CLI Run
```powershell
Set-Location "C:\Users\saket\VITMAS-Engineering-Lab\02-PROJECTS\p01-probability-sim"
& "..\..\.venv\Scripts\Activate.ps1"
python -m p01_sim.cli --trials 50000 --seed 42
```

Stdout (exit code `0`):
```text
P01 Probability Simulation Laboratory | trials=50,000 | seed=42
----------------------------------------------------------------------------
Coin Heads     : exp=0.498300 | theo=0.500000 | abs_err=0.001700
Fair Die (1..6): max_err=0.001193 | theo=0.166667 | chi2_p=0.9658
Birthday (1-80): max_err=0.003168 | rmse=0.000942 | 50%_n=23 (theo 23)
Monte Carlo pi : exp=3.151840 | theo=3.141593 | abs_err=0.010247
Monty Stay     : exp=0.331840 | theo=0.333333 | abs_err=0.001493
Monty Switch   : exp=0.668160 | theo=0.666667 | abs_err=0.001493
Gambler's Ruin : exp=0.499920 | theo=0.500000 | mean_steps=99.63 (theo 100.00)
----------------------------------------------------------------------------
Outputs written to: C:\Users\saket\VITMAS-Engineering-Lab\02-PROJECTS\p01-probability-sim\outputs
Generated plots: coin_dice_convergence.png, birthday_paradox.png, monte_carlo_pi.png, monty_hall.png, gamblers_ruin.png
```

### Command 2: Pytest Suite
```powershell
python -m pytest -v
```

Stdout (exit code `0`):
```text
============================= test session starts =============================
platform win32 -- Python 3.14.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\saket\VITMAS-Engineering-Lab\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\saket\VITMAS-Engineering-Lab\02-PROJECTS\p01-probability-sim
configfile: pyproject.toml
testpaths: tests
collecting ... collected 22 items

tests/test_simulations.py::test_determinism_identical_and_distinct_seeds PASSED [  4%]
tests/test_simulations.py::test_exact_theoretical_formulas PASSED        [  9%]
tests/test_simulations.py::test_birthday_lengths_bounds_and_accuracy PASSED [ 13%]
tests/test_simulations.py::test_monty_hall_win_rate_bounds_and_complement PASSED [ 18%]
tests/test_simulations.py::test_coin_dice_and_pi_convergence_bounds PASSED [ 22%]
tests/test_simulations.py::test_gamblers_ruin_matches_theory[0.5] PASSED [ 27%]
tests/test_simulations.py::test_gamblers_ruin_matches_theory[0.45] PASSED [ 31%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>0] PASSED [ 36%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>1] PASSED [ 40%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>2] PASSED [ 45%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>3] PASSED [ 50%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>4] PASSED [ 54%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>5] PASSED [ 59%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>6] PASSED [ 63%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>7] PASSED [ 68%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>8] PASSED [ 72%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>9] PASSED [ 77%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>10] PASSED [ 81%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>11] PASSED [ 86%]
tests/test_simulations.py::test_invalid_inputs_raise_value_error[<lambda>12] PASSED [ 90%]
tests/test_simulations.py::test_cli_output_file_creation PASSED          [ 95%]
tests/test_smoke.py::test_package_importable PASSED                      [100%]

============================= 22 passed in 6.64s ==============================
```

## 3. Scope & Integrity Check
- `02-PROJECTS/p02-gradient-descent`, `02-PROJECTS/p03-graph-algorithms`, `02-PROJECTS/p04-env-intelligence`, and `04-SUBMISSION/` were not modified.
- All metrics in `README.md` and this audit report match `outputs/summary.json` with zero fabricated numbers.

## 4. Open Defects / Assumptions
- `01-SOURCE-OF-TRUTH/` has no PDF/dataset files on disk; Task 1 requirements were verified against the authoritative specification in the user prompt and archived in `03-AGENT-REPORTS/p01-task1-extract.md`.
- No open code or test defects.
