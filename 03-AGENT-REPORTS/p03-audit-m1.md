# P03 Pass 1 Audit Report (M1)

- **Project**: P03 — Graph Algorithm Laboratory (`02-PROJECTS/p03-graph-algorithms/`)
- **Date**: 2026-12-22
- **Spec Status**: `UNVERIFIED_SPEC` (see `03-AGENT-REPORTS/p03-task-extract.md`; no PDF/dataset in `01-SOURCE-OF-TRUTH/`)
- **Status**: **READY_FOR_PASS_2**

## 1. Read-Only Code & Test Audit

- `src/p03_graph/graph.py`: Enforces strict vertex bounds `[0, num_nodes)`, finite weights (rejecting `NaN`/`inf`/`bool`), no self-loops, and no duplicate directed/undirected edges. Randomized graphs derive child RNGs via `numpy.random.SeedSequence`.
- `src/p03_graph/algorithms.py`: Implements `dijkstra` (rejecting negative weights), `bellman_ford` (raising `NegativeCycleError` on reachable negative cycles), deterministic `bfs` / `dfs`, `connected_components`, `kruskal_mst`, and `prim_mst`, cross-checked against `scipy.sparse.csgraph` and `brute_force_mst_weight` oracles.
- `src/p03_graph/cli.py`: Emits deterministic `outputs/summary.json` (`allow_nan=False`, `spec_status: "UNVERIFIED_SPEC"`).
- `tests/test_algorithms.py`: 28 tests (+ 1 in `tests/test_smoke.py` = 29 total) covering invalid inputs, Dijkstra/Bellman-Ford/SciPy parity, Kruskal/Prim/SciPy/brute-force MST parity, single-node, zero-weight, disconnected components, reachable/unreachable negative cycles, and CLI JSON determinism.

## 2. Exact Commands & Raw Output

From `C:\Users\saket\VITMAS-Engineering-Lab\02-PROJECTS\p03-graph-algorithms` with `.venv` active:

### CLI Run
```powershell
python -m p03_graph.cli --seed 42 --output outputs/summary.json
```

Raw stdout (exit code `0`):
```text
P03 Graph Algorithm Laboratory | spec_status=UNVERIFIED_SPEC | seed=42
--------------------------------------------------------------------------
Oracle [undirected_shortest_path_parity   ]: PASS
Oracle [directed_shortest_path_parity     ]: PASS
Oracle [undirected_mst_parity             ]: PASS
Oracle [small_mst_brute_force_parity      ]: PASS
Oracle [disconnected_forest_parity        ]: PASS
Oracle [signed_bellman_ford_scipy_parity  ]: PASS
Oracle [negative_cycle_detected           ]: PASS
--------------------------------------------------------------------------
Small MST Oracle (n=6, m=11): Kruskal=21.7802 | Prim=21.7802 | BruteForce=21.7802 | SciPy=21.7802
Summary JSON written to: C:\Users\saket\VITMAS-Engineering-Lab\02-PROJECTS\p03-graph-algorithms\outputs\summary.json
```

### Pytest Suite
```powershell
python -m pytest -v
```

Raw stdout (exit code `0`):
```text
============================= test session starts =============================
platform win32 -- Python 3.14.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\saket\VITMAS-Engineering-Lab\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\saket\VITMAS-Engineering-Lab\02-PROJECTS\p03-graph-algorithms
configfile: pyproject.toml
testpaths: tests
collecting ... collected 29 items

tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>0] PASSED [  3%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>1] PASSED [  6%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>2] PASSED [ 10%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>3] PASSED [ 13%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>4] PASSED [ 17%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>5] PASSED [ 20%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>6] PASSED [ 24%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>7] PASSED [ 27%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>8] PASSED [ 31%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>9] PASSED [ 34%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>10] PASSED [ 37%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>11] PASSED [ 41%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>12] PASSED [ 44%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>13] PASSED [ 48%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>14] PASSED [ 51%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>15] PASSED [ 55%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>16] PASSED [ 58%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>17] PASSED [ 62%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>18] PASSED [ 65%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>19] PASSED [ 68%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>20] PASSED [ 72%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>21] PASSED [ 75%]
tests/test_algorithms.py::test_invalid_graph_and_algorithm_inputs_raise_value_error[<lambda>22] PASSED [ 79%]
tests/test_algorithms.py::test_shortest_path_oracle_parity_directed_and_undirected PASSED [ 82%]
tests/test_algorithms.py::test_mst_oracle_parity_kruskal_prim_scipy_bruteforce PASSED [ 86%]
tests/test_algorithms.py::test_single_node_and_disconnected_edge_cases PASSED [ 89%]
tests/test_algorithms.py::test_negative_weights_and_negative_cycle_guard PASSED [ 93%]
tests/test_algorithms.py::test_determinism_and_cli_json_output PASSED    [ 96%]
tests/test_smoke.py::test_package_importable PASSED                      [100%]

============================= 29 passed in 0.40s ==============================
```

## 3. Spec Gaps (Deferred to Pass 2)
- Authoritative VITMAS P03 PDF/dataset is not yet in `01-SOURCE-OF-TRUTH/`.
- Pass 2 must verify any mandated domain graph datasets, extra algorithms (e.g., Floyd-Warshall, topological sort, max-flow), or visualizations.

## 4. Scope Check
- `02-PROJECTS/p01-probability-sim`, `02-PROJECTS/p02-gradient-descent`, `02-PROJECTS/p04-env-intelligence`, `00-GOVERNANCE/SOURCE_MANIFEST.md`, and `04-SUBMISSION/` were not modified.
