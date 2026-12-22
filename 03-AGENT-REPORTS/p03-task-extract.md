# P03 Task Specification Extract

- **Project**: P03 — Graph Algorithm Laboratory (`02-PROJECTS/p03-graph-algorithms/`)
- **Spec Status**: `UNVERIFIED_SPEC`
- **Source Check**: `03-AGENT-REPORTS/p03-task-extract.md` was absent and `01-SOURCE-OF-TRUTH/` contains no PDF or dataset files. Full VITMAS assignment sign-off cannot be claimed until the authoritative P03 PDF/dataset is provided.

## Pass 1 Baseline Requirements (Prompt-Mandated)

| ID | Requirement | Pass 1 Baseline Scope |
| :--- | :--- | :--- |
| `P03-B1` | Graph representation & validation | Directed and undirected weighted `Graph` rejecting `NaN`/`inf` weights, out-of-range vertices, self-loops, and duplicate/multi-edges. |
| `P03-B2` | Core graph algorithms | Implement Dijkstra, Bellman-Ford (with `NegativeCycleError` guard), BFS, DFS, connected components, Kruskal MST, and Prim MST. |
| `P03-B3` | Reference oracle checks | Cross-check Dijkstra vs Bellman-Ford & `scipy.sparse.csgraph.shortest_path`, and validate MST weight against Kruskal/Prim/SciPy/brute-force oracles. |
| `P03-B4` | Reproducible generators | Derive randomized graph generators via `numpy.random.SeedSequence`. |
| `P03-B5` | Deterministic CLI JSON summary | Implement `p03_graph.cli` writing deterministic JSON (`outputs/summary.json`) tagged with `spec_status: "UNVERIFIED_SPEC"`. |
| `P03-B6` | Automated `pytest` suite | Pass `python -m pytest -v` with 0 failures, 0 skips, 0 xfails covering oracle parity, disconnected/single-node/negative-cycle edge cases, and determinism. |

## Spec Gaps for Pass 2

- Authoritative VITMAS P03 PDF/prompt graph datasets, scale targets, or domain-specific graph problems.
- Any mandated additional algorithms (e.g., Floyd-Warshall, topological sort, A*, max-flow, or centrality metrics).
- Required Matplotlib/NetworkX visualizations or complexity-scaling plots and report questions.
