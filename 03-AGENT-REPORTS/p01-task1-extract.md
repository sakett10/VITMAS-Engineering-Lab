# P01 Task 1 Specification Extract

- **Project**: P01 — Probability Simulation Laboratory (`02-PROJECTS/p01-probability-sim/`)
- **Source Status**: `01-SOURCE-OF-TRUTH/` currently contains no PDF or dataset files; this extract records the authoritative Task 1 specification supplied directly in the user prompt.

## Requirements

| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| `T1-R1` | Four core probability simulations | Implement Coin Flip & Dice Roll, Birthday Problem (group sizes `1..80` inclusive), Monte Carlo $\pi$ estimation, and Monty Hall problem in clean modules under `src/p01_sim/`. |
| `T1-R2` | Reproducible RNG | Use `numpy.random.SeedSequence` with explicit child seeds spawned per simulation. |
| `T1-R3` | Exact theoretical calculations | Compute exact theoretical baselines programmatically: coin heads `0.5`, fair 6-sided die `1/6`, birthday $1 - \prod_{k=0}^{n-1} \frac{365 - k}{365}$ for $n \in [1, 80]$, $\pi = \text{math.pi}$, Monty Hall stay `1/3` vs switch `2/3`. |
| `T1-R4` | Annotated Matplotlib figures | Produce $\ge 1$ Matplotlib PNG per simulation with title, axis labels, and readable text annotations explaining convergence or paradox behavior, generated strictly from computed arrays/summaries. |
| `T1-R5` | Summary JSON & interpretation | Generate `outputs/summary.json` comparing experimental vs theoretical results, and document exact run commands and concise interpretation in `README.md` grounded strictly in `outputs/summary.json` with zero fabricated metrics. |
| `T1-R6` | Optional Gambler's Ruin module | Implement Gambler's Ruin simulation (`src/p01_sim/gamblers_ruin.py`) with exact theoretical ruin probability / expected duration comparison and annotated PNG plot. |
| `T1-R7` | Packaging & dependencies | Declare `numpy`, `scipy`, `matplotlib`, and `pytest` (`dev`) in `pyproject.toml` so fresh `.venv` installs match runtime needs. |
| `T1-R8` | Automated verification | Pass `python -m p01_sim.cli --trials 50000 --seed 42` and `python -m pytest -v` (0 failures, 0 skips, 0 xfails) covering determinism, Birthday `1..80` in `[0, 1]`, Monty Hall bounds, invalid inputs, and output file creation. |
