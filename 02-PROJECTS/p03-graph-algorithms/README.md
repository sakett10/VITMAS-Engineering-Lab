# P03: Graph Algorithm Laboratory

- **Spec Status**: `UNVERIFIED_SPEC` (see [p03-task-extract.md](../../03-AGENT-REPORTS/p03-task-extract.md); `01-SOURCE-OF-TRUTH/` has no P03 PDF or dataset yet, so full VITMAS assignment compliance is not claimed).
- **Current Milestone**: Pass 2 Complete — **AUDITED_CONDITIONAL** (see [p03-audit-final.md](../../03-AGENT-REPORTS/p03-audit-final.md)).

## Setup & Execution

From `02-PROJECTS/p03-graph-algorithms/` with the workspace `.venv` active:

```powershell
..\..\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m p03_graph.cli --seed 42 --output outputs/summary.json
python -m pytest -v
```

To regenerate plots strictly from an existing `outputs/summary.json`:

```powershell
python -m p03_graph.cli --from-summary outputs/summary.json
```

## Architecture

- [`src/p03_graph/graph.py`](src/p03_graph/graph.py): Weighted directed/undirected `Graph` with strict validation (rejecting `NaN`/`inf` weights, out-of-range vertices, self-loops, and duplicate/multi-edges) and `SeedSequence`-backed `generate_random_graph`.
- [`src/p03_graph/algorithms.py`](src/p03_graph/algorithms.py): `dijkstra`, `bellman_ford` (with `NegativeCycleError`), `bfs`, `dfs`, `connected_components`, `kruskal_mst`, `prim_mst`, SciPy & brute-force reference oracles, `run_benchmark_suite`, and `measure_runtime_scaling`.
- [`src/p03_graph/plotting.py`](src/p03_graph/plotting.py): Headless Matplotlib (`Agg`) visualisations (`plot_oracle_parity`, `plot_runtime_scaling`).
- [`src/p03_graph/cli.py`](src/p03_graph/cli.py): Deterministic CLI runner writing `outputs/summary.json` and PNG figures.
- [`tests/test_algorithms.py`](tests/test_algorithms.py) & [`tests/test_plotting.py`](tests/test_plotting.py): Automated `pytest` suite (`32` tests total including `tests/test_smoke.py`).

## Pass 2 Results (`seed=42`)

### Oracle & Edge-Case Parity ([`outputs/summary.json`](outputs/summary.json))

- **Oracle Checks**: `8/8 PASS` (`undirected_shortest_path_parity`, `directed_shortest_path_parity`, `undirected_mst_parity`, `small_mst_brute_force_parity`, `disconnected_forest_parity`, `signed_bellman_ford_scipy_parity`, `negative_cycle_detected`, `scaling_suite_parity`).
- **Small MST Oracle (`n=6, m=11`)**: Kruskal = `21.7802`, Prim = `21.7802`, Brute-Force = `21.7802`, SciPy = `21.7802` (`max_diff = 0.00e+00`).
- **12-Node Undirected Connected MST (`n=12, m=27`)**: `37.9149` (Kruskal = Prim = SciPy).
- **Disconnected Fixture (`n=7, m=5`)**: `3` components, spanning forest weight = `11.0000`, unreachable nodes `[4, 5, 6]`.

### Empirical Wall-Clock Scaling (Python 3.14, Median of 3 Runs)

*Note: Figures below are empirical wall-clock measurements from the CLI run on this machine, not asymptotic complexity proofs.*

| `V` | `E` (`p=0.35`) | MST Weight | Dijkstra (ms) | Bellman-Ford (ms) | Kruskal (ms) | Prim (ms) | Oracle Parity |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10` | `21` | `59.1675` | `0.018` | `0.022` | `0.025` | `0.019` | `True` |
| `25` | `110` | `101.2425` | `0.052` | `0.108` | `0.097` | `0.067` | `True` |
| `50` | `455` | `108.1117` | `0.170` | `0.402` | `0.371` | `0.207` | `True` |
| `75` | `1008` | `137.2575` | `0.316` | `0.857` | `0.824` | `0.484` | `True` |
| `100` | `1774` | `163.7216` | `0.656` | `1.813` | `1.773` | `0.742` | `True` |

### Visualisations

- Oracle & edge-case parity: [`outputs/oracle_parity.png`](outputs/oracle_parity.png)
- Empirical runtime scaling: [`outputs/runtime_scaling.png`](outputs/runtime_scaling.png)
