# P01: Probability Simulation Laboratory

VITMAS Task 1 implementation covering four classic probability simulations plus an optional Gambler's Ruin random-walk module, with `numpy.random.SeedSequence` reproducibility, exact theoretical baselines, annotated Matplotlib plots, and `pytest` verification.

## Setup & Execution

From `02-PROJECTS/p01-probability-sim/` with the workspace `.venv` active:

```powershell
..\..\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m p01_sim.cli --trials 50000 --seed 42
python -m pytest -v
```

Optional CLI flags:
- `--no-gamblers-ruin`: run only the 4 core simulations.
- `--output-dir <path>`: customize output directory (default: `outputs`).
- `--ruin-trials`, `--ruin-start`, `--ruin-target`, `--ruin-prob`: customize Gambler's Ruin parameters.

## Architecture

- [`src/p01_sim/metrics.py`](src/p01_sim/metrics.py): Input validation, exact theoretical formulas, error metrics, binomial and chi-square diagnostics.
- [`src/p01_sim/simulations.py`](src/p01_sim/simulations.py): Core simulations (`simulate_coin_and_dice`, `simulate_birthday_problem`, `simulate_monte_carlo_pi`, `simulate_monty_hall`) and `spawn_simulation_rngs`.
- [`src/p01_sim/gamblers_ruin.py`](src/p01_sim/gamblers_ruin.py): Optional 1D absorbing-barrier Gambler's Ruin simulation (`simulate_gamblers_ruin`).
- [`src/p01_sim/plotting.py`](src/p01_sim/plotting.py): Headless Matplotlib (`Agg`) plotting functions producing annotated PNGs strictly from simulation results.
- [`src/p01_sim/cli.py`](src/p01_sim/cli.py): CLI entrypoint generating `outputs/summary.json` and PNG figures.
- [`tests/test_simulations.py`](tests/test_simulations.py): Automated `pytest` suite covering determinism, theoretical baselines, bounds, input validation, and CLI outputs.

## Experimental vs. Theoretical Results (`trials=50,000`, `seed=42`)

All metrics below are taken directly from [`outputs/summary.json`](outputs/summary.json).

| Simulation | Metric | Experimental | Theoretical | Absolute Error |
| :--- | :--- | :---: | :---: | :---: |
| Coin Flip | $P(\text{Heads})$ | `0.498300` (`24,915 / 50,000`) | `0.500000` | `0.001700` |
| Fair 6-Sided Die | Max face frequency error | `0.165740`–`0.167860` | `0.166667` | `0.001193` |
| Birthday (`n = 23`) | $P(\ge 1 \text{ match})$ | `0.506460` | `0.507297` | `0.000837` |
| Birthday (`n = 50`) | $P(\ge 1 \text{ match})$ | `0.969900` | `0.970374` | `0.000474` |
| Birthday (`1..80`) | Curve max error / RMSE | `max = 0.003168` | `50% at n = 23` | `RMSE = 0.000942` |
| Monte Carlo $\pi$ | $\hat{\pi}$ | `3.151840` (`39,398 / 50,000` inside) | `3.141593` | `0.010247` |
| Monty Hall (Stay) | Win rate | `0.331840` (`16,592 / 50,000`) | `0.333333` | `0.001493` |
| Monty Hall (Switch) | Win rate | `0.668160` (`33,408 / 50,000`) | `0.666667` | `0.001493` |
| Gambler's Ruin (`10 -> 20, p=0.5`) | Ruin prob / Mean steps | `0.499920` / `99.63` | `0.500000` / `100.00` | `0.000080` / `0.37` |

### Concise Interpretation

1. **Law of Large Numbers (Coin & Die)** ([`outputs/coin_dice_convergence.png`](outputs/coin_dice_convergence.png)): At $N = 50{,}000$, the coin heads proportion (`0.498300`) lies within $0.76\,\text{SE}$ of `0.500000` (binomial $p = 0.450$), and the 6-sided die face frequencies show no departure from uniformity ($\chi^2 = 0.96$, $p = 0.966$).
2. **Birthday Paradox (`n = 1..80`)** ([`outputs/birthday_paradox.png`](outputs/birthday_paradox.png)): Because pairwise comparisons grow as $\binom{n}{2}$, collision probability crosses $50\%$ at $n = 23$ (`0.506460` experimental vs. `0.507297` theoretical) and reaches `0.969900` by $n = 50$, tracking the exact curve with `RMSE = 0.000942`.
3. **Monte Carlo $\pi$** ([`outputs/monte_carlo_pi.png`](outputs/monte_carlo_pi.png)): Uniform sampling on $[-1, 1]^2$ yields $\hat{\pi} = 3.151840$ (`0.326%` relative error, theoretical $\text{SE} = 0.007344$), demonstrating the characteristic $O(N^{-1/2})$ Monte Carlo convergence rate.
4. **Monty Hall Paradox** ([`outputs/monty_hall.png`](outputs/monty_hall.png)): Switching wins `0.668160` vs. staying `0.331840` (`+33.63` percentage-point advantage), confirming that the host's informed reveal concentrates the $2/3$ probability of the unchosen doors onto the remaining closed door.
5. **Gambler's Ruin (Optional)** ([`outputs/gamblers_ruin.png`](outputs/gamblers_ruin.png)): Starting at wealth $10$ with target $20$ under fair bets ($p = 0.50$), experimental ruin probability (`0.499920`) and mean absorption time (`99.63` steps) closely match exact random-walk theory (`0.500000` and `100.00` steps, `0` truncated trials).
