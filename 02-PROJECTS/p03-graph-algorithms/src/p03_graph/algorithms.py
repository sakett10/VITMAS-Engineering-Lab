"""Core graph algorithms, reference oracles, and Pass 1 benchmark suite."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import itertools
import math
import statistics
import time
from typing import Any

import numpy as np
from scipy.sparse.csgraph import csgraph_from_dense, minimum_spanning_tree, shortest_path

from p03_graph.graph import (
    Edge,
    Graph,
    generate_random_graph,
    spawn_graph_rngs,
    validate_non_negative_int,
    validate_positive_int,
    validate_vertex,
)

_EPS = 1e-12


class NegativeCycleError(ValueError):
    """Raised when Bellman-Ford detects a negative-weight cycle reachable from source."""

    def __init__(self, message: str, cycle_nodes: tuple[int, ...] | None = None) -> None:
        super().__init__(message)
        self.cycle_nodes = cycle_nodes


class _DisjointSet:
    """Union-Find with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self._parent = list(range(n))
        self._rank = [0] * n

    def find(self, x: int) -> int:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        return True


@dataclass(frozen=True)
class ShortestPathResult:
    """Single-source shortest-path distances and predecessor tree."""

    algorithm: str
    source: int
    distances: dict[int, float]
    predecessors: dict[int, int | None]
    unreachable_nodes: list[int]

    def reconstruct_path(self, target: int) -> list[int] | None:
        """Reconstruct shortest path from source to *target*, or None if unreachable."""
        if target not in self.distances:
            raise ValueError(f"target ({target}) out of range")
        if math.isinf(self.distances[target]):
            return None
        path: list[int] = []
        cur: int | None = target
        while cur is not None:
            path.append(cur)
            cur = self.predecessors[cur]
        path.reverse()
        return path

    def to_dict(self) -> dict[str, Any]:
        """Serialize distances/predecessors to strict JSON (inf -> None)."""
        return {
            "algorithm": self.algorithm,
            "source": int(self.source),
            "distances": {
                str(k): (None if math.isinf(v) else float(v))
                for k, v in self.distances.items()
            },
            "predecessors": {
                str(k): (None if v is None else int(v))
                for k, v in self.predecessors.items()
            },
            "unreachable_nodes": [int(n) for n in self.unreachable_nodes],
        }


@dataclass(frozen=True)
class TraversalResult:
    """BFS or DFS traversal order, depths, and parent map."""

    algorithm: str
    source: int
    visit_order: list[int]
    depths: dict[int, int]
    parents: dict[int, int | None]

    def to_dict(self) -> dict[str, Any]:
        """Serialize traversal to native Python types."""
        return {
            "algorithm": self.algorithm,
            "source": int(self.source),
            "visit_order": [int(v) for v in self.visit_order],
            "depths": {str(k): int(v) for k, v in self.depths.items()},
            "parents": {
                str(k): (None if v is None else int(v))
                for k, v in self.parents.items()
            },
        }


@dataclass(frozen=True)
class ComponentsResult:
    """Undirected connected components summary."""

    components: list[list[int]]
    component_count: int
    is_connected: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize components to native Python types."""
        return {
            "components": [[int(v) for v in comp] for comp in self.components],
            "component_count": int(self.component_count),
            "is_connected": bool(self.is_connected),
        }


@dataclass(frozen=True)
class MSTResult:
    """Minimum spanning tree or forest result."""

    algorithm: str
    edges: list[Edge]
    total_weight: float
    is_spanning_tree: bool
    component_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize MST/forest to native Python types."""
        return {
            "algorithm": self.algorithm,
            "edges": [e.to_dict() for e in self.edges],
            "edge_count": int(len(self.edges)),
            "total_weight": float(self.total_weight),
            "is_spanning_tree": bool(self.is_spanning_tree),
            "component_count": int(self.component_count),
        }


def dijkstra(graph: Graph, source: int) -> ShortestPathResult:
    """Single-source shortest paths for graphs with non-negative edge weights."""
    src = validate_vertex("source", source, graph.num_nodes)
    if graph.has_negative_edges():
        raise ValueError("Dijkstra requires non-negative edge weights")

    n = graph.num_nodes
    dist = {v: math.inf for v in range(n)}
    pred: dict[int, int | None] = {v: None for v in range(n)}
    dist[src] = 0.0

    heap: list[tuple[float, int]] = [(0.0, src)]
    while heap:
        d_u, u = heapq.heappop(heap)
        if d_u > dist[u] + _EPS:
            continue
        for v, w in graph.neighbors(u):
            cand = d_u + w
            if cand < dist[v] - _EPS:
                dist[v] = cand
                pred[v] = u
                heapq.heappush(heap, (cand, v))

    unreachable = [v for v in range(n) if math.isinf(dist[v])]
    return ShortestPathResult(
        algorithm="dijkstra",
        source=src,
        distances=dist,
        predecessors=pred,
        unreachable_nodes=unreachable,
    )


def bellman_ford(graph: Graph, source: int) -> ShortestPathResult:
    """Single-source shortest paths supporting negative weights with cycle detection."""
    src = validate_vertex("source", source, graph.num_nodes)
    n = graph.num_nodes
    dist = {v: math.inf for v in range(n)}
    pred: dict[int, int | None] = {v: None for v in range(n)}
    dist[src] = 0.0

    directed_edges: list[tuple[int, int, float]] = []
    for u in range(n):
        for v, w in graph.neighbors(u):
            directed_edges.append((u, v, w))

    for _ in range(n - 1):
        updated = False
        for u, v, w in directed_edges:
            if not math.isinf(dist[u]) and dist[u] + w < dist[v] - _EPS:
                dist[v] = dist[u] + w
                pred[v] = u
                updated = True
        if not updated:
            break

    for u, v, w in directed_edges:
        if not math.isinf(dist[u]) and dist[u] + w < dist[v] - _EPS:
            raise NegativeCycleError(
                f"Negative-weight cycle reachable from source {src} via edge ({u}, {v})",
                cycle_nodes=(u, v),
            )

    unreachable = [v for v in range(n) if math.isinf(dist[v])]
    return ShortestPathResult(
        algorithm="bellman_ford",
        source=src,
        distances=dist,
        predecessors=pred,
        unreachable_nodes=unreachable,
    )


def bfs(graph: Graph, source: int) -> TraversalResult:
    """Deterministic Breadth-First Search from *source*."""
    src = validate_vertex("source", source, graph.num_nodes)
    visited = {src}
    order: list[int] = []
    depths: dict[int, int] = {src: 0}
    parents: dict[int, int | None] = {src: None}
    queue: deque[int] = deque([src])

    while queue:
        u = queue.popleft()
        order.append(u)
        for v, _ in graph.neighbors(u):
            if v not in visited:
                visited.add(v)
                depths[v] = depths[u] + 1
                parents[v] = u
                queue.append(v)

    return TraversalResult(
        algorithm="bfs",
        source=src,
        visit_order=order,
        depths=depths,
        parents=parents,
    )


def dfs(graph: Graph, source: int) -> TraversalResult:
    """Deterministic iterative Depth-First Search (ascending neighbor order)."""
    src = validate_vertex("source", source, graph.num_nodes)
    visited: set[int] = set()
    order: list[int] = []
    depths: dict[int, int] = {src: 0}
    parents: dict[int, int | None] = {src: None}
    stack: list[int] = [src]

    while stack:
        u = stack.pop()
        if u in visited:
            continue
        visited.add(u)
        order.append(u)
        for v, _ in reversed(graph.neighbors(u)):
            if v not in visited:
                parents[v] = u
                depths[v] = depths[u] + 1
                stack.append(v)

    return TraversalResult(
        algorithm="dfs",
        source=src,
        visit_order=order,
        depths=depths,
        parents=parents,
    )


def connected_components(graph: Graph) -> ComponentsResult:
    """Find sorted connected components of an undirected graph."""
    if graph.directed:
        raise ValueError("connected_components requires an undirected graph")

    n = graph.num_nodes
    visited = [False] * n
    comps: list[list[int]] = []

    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v, _ in graph.neighbors(u):
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
        comps.append(sorted(comp))

    return ComponentsResult(
        components=comps,
        component_count=len(comps),
        is_connected=len(comps) == 1,
    )


def kruskal_mst(graph: Graph, *, require_connected: bool = False) -> MSTResult:
    """Compute Minimum Spanning Tree (or Forest) using Kruskal's algorithm."""
    if graph.directed:
        raise ValueError("kruskal_mst requires an undirected graph")

    n = graph.num_nodes
    dsu = _DisjointSet(n)
    sorted_edges = sorted(graph.edges(), key=lambda e: (e.weight, e.u, e.v))

    selected: list[Edge] = []
    total_weight = 0.0
    for edge in sorted_edges:
        if dsu.union(edge.u, edge.v):
            selected.append(edge)
            total_weight += edge.weight

    comp_count = len({dsu.find(v) for v in range(n)})
    is_tree = comp_count == 1 and len(selected) == n - 1
    if require_connected and not is_tree:
        raise ValueError(
            f"Graph is disconnected ({comp_count} components); spanning tree does not exist"
        )

    return MSTResult(
        algorithm="kruskal",
        edges=selected,
        total_weight=float(total_weight),
        is_spanning_tree=is_tree,
        component_count=comp_count,
    )


def prim_mst(
    graph: Graph, start: int = 0, *, require_connected: bool = False
) -> MSTResult:
    """Compute Minimum Spanning Tree (or Forest) using Prim's algorithm."""
    if graph.directed:
        raise ValueError("prim_mst requires an undirected graph")
    start_v = validate_vertex("start", start, graph.num_nodes)

    n = graph.num_nodes
    visited = [False] * n
    selected: list[Edge] = []
    total_weight = 0.0
    comp_count = 0

    seed_order = [start_v] + [v for v in range(n) if v != start_v]
    for root in seed_order:
        if visited[root]:
            continue
        comp_count += 1
        visited[root] = True
        heap: list[tuple[float, int, int]] = []
        for nbr, w in graph.neighbors(root):
            heapq.heappush(heap, (w, root, nbr))

        while heap:
            w, u, v = heapq.heappop(heap)
            if visited[v]:
                continue
            visited[v] = True
            lo, hi = (u, v) if u < v else (v, u)
            selected.append(Edge(u=lo, v=hi, weight=w))
            total_weight += w
            for nbr, nw in graph.neighbors(v):
                if not visited[nbr]:
                    heapq.heappush(heap, (nw, v, nbr))

    is_tree = comp_count == 1 and len(selected) == n - 1
    if require_connected and not is_tree:
        raise ValueError(
            f"Graph is disconnected ({comp_count} components); spanning tree does not exist"
        )

    return MSTResult(
        algorithm="prim",
        edges=selected,
        total_weight=float(total_weight),
        is_spanning_tree=is_tree,
        component_count=comp_count,
    )


def brute_force_mst_weight(graph: Graph) -> float:
    """Exact brute-force MST weight oracle for small connected undirected graphs."""
    if graph.directed:
        raise ValueError("brute_force_mst_weight requires an undirected graph")
    n = graph.num_nodes
    edges = graph.edges()
    if n > 8 or len(edges) > 18:
        raise ValueError("brute_force_mst_weight is restricted to n <= 8 and m <= 18")
    if n == 1:
        return 0.0

    best_weight = math.inf
    for subset in itertools.combinations(edges, n - 1):
        dsu = _DisjointSet(n)
        weight_sum = 0.0
        acyclic = True
        for edge in subset:
            if not dsu.union(edge.u, edge.v):
                acyclic = False
                break
            weight_sum += edge.weight
        if acyclic and len({dsu.find(v) for v in range(n)}) == 1:
            if weight_sum < best_weight:
                best_weight = weight_sum

    if math.isinf(best_weight):
        raise ValueError("Graph is disconnected; no spanning tree exists")
    return float(best_weight)


def scipy_mst_weight(graph: Graph) -> float:
    """Reference SciPy csgraph minimum_spanning_tree total weight oracle."""
    if graph.directed:
        raise ValueError("scipy_mst_weight requires an undirected graph")
    dense = graph.to_dense_matrix(missing_value=math.inf)
    np.fill_diagonal(dense, math.inf)
    sparse_mat = csgraph_from_dense(dense, null_value=math.inf)
    mst = minimum_spanning_tree(sparse_mat)
    return float(mst.sum())


def scipy_shortest_path_distances(graph: Graph, source: int) -> dict[int, float]:
    """Reference SciPy csgraph shortest_path distance oracle."""
    src = validate_vertex("source", source, graph.num_nodes)
    dense = graph.to_dense_matrix(missing_value=math.inf)
    sparse_mat = csgraph_from_dense(dense, null_value=math.inf)
    method = "BF" if graph.has_negative_edges() else "D"
    dist_arr = shortest_path(
        sparse_mat, directed=graph.directed, indices=src, method=method
    )
    return {v: float(dist_arr[v]) for v in range(graph.num_nodes)}


@dataclass(frozen=True)
class TopologicalSortResult:
    """Topological ordering and cycle detection result for a directed graph."""

    algorithm: str
    has_cycle: bool
    order: list[int]
    visited_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize topological sort result to native Python types."""
        return {
            "algorithm": self.algorithm,
            "has_cycle": bool(self.has_cycle),
            "order": [int(v) for v in self.order],
            "visited_count": int(self.visited_count),
        }


def topological_sort_kahn(graph: Graph) -> TopologicalSortResult:
    """Kahn's BFS-style in-degree topological sort (no external topo libraries).

    Approach:
      1. Compute in-degree for every vertex u in [0, V).
      2. Push all zero-in-degree vertices onto a min-heap (deterministic tie-break).
      3. Repeatedly pop the smallest ready vertex, append to order, and decrement
         in-degrees of its outgoing neighbors; push any neighbor reaching 0.
      4. If len(order) < V, at least one directed cycle exists.

    Complexity:
      - Time : O((V + E) log V) with deterministic min-heap (O(V + E) with FIFO queue).
      - Space: O(V) auxiliary for in-degrees, heap, and output order.
    """
    if not graph.directed:
        raise ValueError("topological_sort_kahn requires a directed graph")

    n = graph.num_nodes
    in_degree = [0] * n
    for u in range(n):
        for v, _ in graph.neighbors(u):
            in_degree[v] += 1

    ready: list[int] = [v for v in range(n) if in_degree[v] == 0]
    heapq.heapify(ready)

    order: list[int] = []
    while ready:
        u = heapq.heappop(ready)
        order.append(u)
        for v, _ in graph.neighbors(u):
            in_degree[v] -= 1
            if in_degree[v] == 0:
                heapq.heappush(ready, v)

    has_cycle = len(order) != n
    return TopologicalSortResult(
        algorithm="kahn_bfs",
        has_cycle=has_cycle,
        order=[] if has_cycle else order,
        visited_count=len(order),
    )


def topological_sort_dfs(graph: Graph) -> TopologicalSortResult:
    """Iterative 3-color DFS cycle detection and post-order topological sort.

    Approach:
      - State 0 = unvisited, 1 = visiting (on active recursion stack), 2 = visited.
      - Any edge to a state-1 vertex witnesses a back-edge and thus a cycle.
      - Reversing post-order emission yields a valid topological ordering when acyclic.

    Complexity:
      - Time : O(V + E) (sorted neighbor iteration from Graph.neighbors).
      - Space: O(V) for color array, explicit stack, and post-order list.
    """
    if not graph.directed:
        raise ValueError("topological_sort_dfs requires a directed graph")

    n = graph.num_nodes
    state = [0] * n
    post_order: list[int] = []

    for start in range(n):
        if state[start] != 0:
            continue
        stack: list[tuple[int, int]] = [(start, 0)]
        state[start] = 1
        while stack:
            u, phase = stack.pop()
            if phase == 1:
                state[u] = 2
                post_order.append(u)
                continue
            stack.append((u, 1))
            for v, _ in reversed(graph.neighbors(u)):
                if state[v] == 1:
                    return TopologicalSortResult(
                        algorithm="dfs_3color",
                        has_cycle=True,
                        order=[],
                        visited_count=len(post_order),
                    )
                if state[v] == 0:
                    state[v] = 1
                    stack.append((v, 0))

    post_order.reverse()
    return TopologicalSortResult(
        algorithm="dfs_3color",
        has_cycle=False,
        order=post_order,
        visited_count=len(post_order),
    )


def topological_sort(graph: Graph, method: str = "kahn") -> TopologicalSortResult:
    """Run topological sort using 'kahn' (or 'bfs') or 'dfs'."""
    key = method.lower().strip()
    if key in {"kahn", "bfs", "kahn_bfs"}:
        return topological_sort_kahn(graph)
    if key in {"dfs", "dfs_3color"}:
        return topological_sort_dfs(graph)
    raise ValueError(f"Unsupported topological sort method {method!r}; use 'kahn' or 'dfs'")


def _build_course_graph(num_courses: int, prerequisites: list[tuple[int, int]]) -> Graph | None:
    """Build directed prerequisite graph (b -> a); return None immediately on self-loop."""
    n = validate_positive_int("num_courses", num_courses)
    seen_edges: set[tuple[int, int]] = set()
    unique_edges: list[tuple[int, int, float]] = []
    for pair in prerequisites:
        if len(pair) != 2:
            raise ValueError(f"Prerequisite pair must have length 2, got {pair!r}")
        course, prereq = pair
        c_idx = validate_vertex("course", course, n)
        p_idx = validate_vertex("prereq", prereq, n)
        if c_idx == p_idx:
            return None
        edge_key = (p_idx, c_idx)
        if edge_key not in seen_edges:
            seen_edges.add(edge_key)
            unique_edges.append((p_idx, c_idx, 1.0))
    return Graph(n, directed=True, edges=unique_edges)


def can_finish_courses(
    num_courses: int,
    prerequisites: list[tuple[int, int]],
    method: str = "kahn",
) -> bool:
    """LeetCode #207 (Course Schedule): return True iff prerequisite graph is a DAG.

    Time Complexity : O(V + E) for DFS / O((V + E) log V) for deterministic Kahn.
    Space Complexity: O(V + E) for adjacency lists and state/in-degree arrays.
    """
    graph = _build_course_graph(num_courses, prerequisites)
    if graph is None:
        return False
    return not topological_sort(graph, method=method).has_cycle


def find_course_order(
    num_courses: int,
    prerequisites: list[tuple[int, int]],
    method: str = "kahn",
) -> list[int]:
    """LeetCode #210 (Course Schedule II): return valid course order or [] if cyclic."""
    graph = _build_course_graph(num_courses, prerequisites)
    if graph is None:
        return []
    res = topological_sort(graph, method=method)
    return [] if res.has_cycle else res.order


def _is_valid_topological_order(graph: Graph, order: list[int]) -> bool:
    if len(order) != graph.num_nodes or set(order) != set(range(graph.num_nodes)):
        return False
    pos = {node: idx for idx, node in enumerate(order)}
    for u in range(graph.num_nodes):
        for v, _ in graph.neighbors(u):
            if pos[u] >= pos[v]:
                return False
    return True


def compare_topological_sort_methods(graph: Graph) -> dict[str, Any]:
    """Compare Kahn (BFS) and 3-color DFS on the same directed graph."""
    kahn_res = topological_sort_kahn(graph)
    dfs_res = topological_sort_dfs(graph)
    kahn_valid = (
        kahn_res.has_cycle
        if kahn_res.has_cycle
        else _is_valid_topological_order(graph, kahn_res.order)
    )
    dfs_valid = (
        dfs_res.has_cycle
        if dfs_res.has_cycle
        else _is_valid_topological_order(graph, dfs_res.order)
    )
    parity = (kahn_res.has_cycle == dfs_res.has_cycle) and kahn_valid and dfs_valid
    return {
        "kahn": kahn_res.to_dict(),
        "dfs": dfs_res.to_dict(),
        "parity": bool(parity),
    }


def _distances_match(d1: dict[int, float], d2: dict[int, float]) -> bool:
    if d1.keys() != d2.keys():
        return False
    for k in d1:
        v1, v2 = d1[k], d2[k]
        if math.isinf(v1) and math.isinf(v2):
            continue
        if not math.isclose(v1, v2, rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True


_DEFAULT_SCALING_SIZES: tuple[int, ...] = (10, 25, 50, 75, 100)


def _generate_scaling_graphs(
    seed: int, sizes: tuple[int, ...] = _DEFAULT_SCALING_SIZES
) -> list[Graph]:
    """Deterministically generate connected undirected graphs for scaling checks."""
    base_seed = validate_non_negative_int("seed", seed)
    _, rngs = spawn_graph_rngs(
        base_seed,
        ("undirected_connected", "directed_non_negative", "small_mst_oracle", "scaling_suite"),
    )
    rng = rngs["scaling_suite"]
    graphs: list[Graph] = []
    for n in sizes:
        n_nodes = validate_positive_int("size", n)
        graphs.append(
            generate_random_graph(
                n_nodes,
                0.35,
                rng,
                directed=False,
                weight_low=1.0,
                weight_high=20.0,
                ensure_connected=True,
            )
        )
    return graphs


def measure_runtime_scaling(
    seed: int = 42,
    sizes: tuple[int, ...] = _DEFAULT_SCALING_SIZES,
    repeats: int = 3,
) -> list[dict[str, Any]]:
    """Measure empirical median wall-clock runtimes (ms) across deterministic graphs."""
    n_repeats = validate_positive_int("repeats", repeats)
    graphs = _generate_scaling_graphs(seed=seed, sizes=sizes)
    timings: list[dict[str, Any]] = []

    for g in graphs:
        d_times: list[float] = []
        bf_times: list[float] = []
        kr_times: list[float] = []
        pr_times: list[float] = []

        for _ in range(n_repeats):
            t0 = time.perf_counter()
            dijkstra(g, 0)
            d_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            bellman_ford(g, 0)
            bf_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            kruskal_mst(g, require_connected=True)
            kr_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            prim_mst(g, start=0, require_connected=True)
            pr_times.append((time.perf_counter() - t0) * 1000.0)

        timings.append(
            {
                "num_nodes": int(g.num_nodes),
                "num_edges": int(g.num_edges),
                "dijkstra_ms": float(statistics.median(d_times)),
                "bellman_ford_ms": float(statistics.median(bf_times)),
                "kruskal_ms": float(statistics.median(kr_times)),
                "prim_ms": float(statistics.median(pr_times)),
            }
        )
    return timings


def run_benchmark_suite(seed: int = 42) -> dict[str, Any]:
    """Run deterministic Pass 1/2 graph benchmarks and oracle parity checks."""
    base_seed = validate_non_negative_int("seed", seed)
    names = ("undirected_connected", "directed_non_negative", "small_mst_oracle", "scaling_suite")
    child_seeds, rngs = spawn_graph_rngs(base_seed, names)

    # 1. Connected undirected graph (12 nodes)
    g_undir = generate_random_graph(
        12,
        0.35,
        rngs["undirected_connected"],
        directed=False,
        weight_low=1.0,
        weight_high=20.0,
        ensure_connected=True,
    )
    d_undir = dijkstra(g_undir, 0)
    bf_undir = bellman_ford(g_undir, 0)
    sc_undir = scipy_shortest_path_distances(g_undir, 0)
    kr_undir = kruskal_mst(g_undir, require_connected=True)
    pr_undir = prim_mst(g_undir, start=0, require_connected=True)
    sc_mst_undir = scipy_mst_weight(g_undir)
    comp_undir = connected_components(g_undir)

    # 2. Directed non-negative graph (10 nodes)
    g_dir = generate_random_graph(
        10,
        0.35,
        rngs["directed_non_negative"],
        directed=True,
        weight_low=0.5,
        weight_high=15.0,
        ensure_connected=True,
    )
    d_dir = dijkstra(g_dir, 0)
    bf_dir = bellman_ford(g_dir, 0)
    sc_dir = scipy_shortest_path_distances(g_dir, 0)

    # 3. Small MST oracle fixture (6 nodes)
    g_small = generate_random_graph(
        6,
        0.5,
        rngs["small_mst_oracle"],
        directed=False,
        weight_low=1.0,
        weight_high=10.0,
        ensure_connected=True,
    )
    kr_small = kruskal_mst(g_small, require_connected=True)
    pr_small = prim_mst(g_small, start=0, require_connected=True)
    bf_mst_small = brute_force_mst_weight(g_small)
    sc_mst_small = scipy_mst_weight(g_small)

    # 4. Disconnected graph (7 nodes, 3 components)
    g_disc = Graph(
        7,
        directed=False,
        edges=[
            (0, 1, 2.0),
            (1, 2, 3.5),
            (2, 3, 1.5),
            (0, 3, 5.0),
            (4, 5, 4.0),
        ],
    )
    d_disc = dijkstra(g_disc, 0)
    comp_disc = connected_components(g_disc)
    kr_disc = kruskal_mst(g_disc, require_connected=False)
    pr_disc = prim_mst(g_disc, start=0, require_connected=False)

    # 5. Signed acyclic directed graph + negative-cycle fixture
    g_signed = Graph(
        5,
        directed=True,
        edges=[
            (0, 1, 6.0),
            (0, 2, 7.0),
            (1, 3, 5.0),
            (1, 2, 8.0),
            (2, 3, -3.0),
            (2, 4, 9.0),
            (3, 4, 2.0),
        ],
    )
    bf_signed = bellman_ford(g_signed, 0)
    sc_signed = scipy_shortest_path_distances(g_signed, 0)

    g_neg_cycle = Graph(
        4,
        directed=True,
        edges=[
            (0, 1, 1.0),
            (1, 2, -2.0),
            (2, 0, -1.0),
            (2, 3, 3.0),
        ],
    )
    neg_cycle_detected = False
    neg_cycle_msg = ""
    try:
        bellman_ford(g_neg_cycle, 0)
    except NegativeCycleError as exc:
        neg_cycle_detected = True
        neg_cycle_msg = str(exc)

    # 6. Single-node fixture
    g_single = Graph(1, directed=False)
    d_single = dijkstra(g_single, 0)
    kr_single = kruskal_mst(g_single, require_connected=True)
    comp_single = connected_components(g_single)

    # 7. Topological sort comparison (DAG vs cyclic Course Schedule #207)
    g_dag = Graph(
        6,
        directed=True,
        edges=[
            (0, 1, 1.0),
            (0, 2, 1.0),
            (1, 3, 1.0),
            (2, 3, 1.0),
            (3, 4, 1.0),
            (2, 5, 1.0),
        ],
    )
    g_cyclic_courses = Graph(
        4,
        directed=True,
        edges=[(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0), (2, 3, 1.0)],
    )
    topo_dag_cmp = compare_topological_sort_methods(g_dag)
    topo_cyc_cmp = compare_topological_sort_methods(g_cyclic_courses)
    topo_parity = (
        topo_dag_cmp["parity"]
        and topo_cyc_cmp["parity"]
        and (not topo_dag_cmp["kahn"]["has_cycle"])
        and topo_cyc_cmp["kahn"]["has_cycle"]
    )

    # 7. Deterministic scaling suite (oracle parity across sizes 10..100)
    scaling_benchmarks: list[dict[str, Any]] = []
    scaling_rng = rngs["scaling_suite"]
    for n_nodes in _DEFAULT_SCALING_SIZES:
        g_sc = generate_random_graph(
            n_nodes,
            0.35,
            scaling_rng,
            directed=False,
            weight_low=1.0,
            weight_high=20.0,
            ensure_connected=True,
        )
        d_sc = dijkstra(g_sc, 0)
        bf_sc = bellman_ford(g_sc, 0)
        kr_sc = kruskal_mst(g_sc, require_connected=True)
        pr_sc = prim_mst(g_sc, start=0, require_connected=True)
        sc_mst_sc = scipy_mst_weight(g_sc)
        sp_ok = _distances_match(d_sc.distances, bf_sc.distances)
        mst_ok = (
            math.isclose(kr_sc.total_weight, pr_sc.total_weight, abs_tol=1e-9)
            and math.isclose(kr_sc.total_weight, sc_mst_sc, abs_tol=1e-9)
        )
        scaling_benchmarks.append(
            {
                "num_nodes": int(g_sc.num_nodes),
                "num_edges": int(g_sc.num_edges),
                "mst_weight": float(kr_sc.total_weight),
                "shortest_path_parity": bool(sp_ok),
                "mst_parity": bool(mst_ok),
            }
        )
    scaling_suite_ok = all(
        row["shortest_path_parity"] and row["mst_parity"] for row in scaling_benchmarks
    )

    oracle_checks = {
        "undirected_shortest_path_parity": (
            _distances_match(d_undir.distances, bf_undir.distances)
            and _distances_match(d_undir.distances, sc_undir)
        ),
        "directed_shortest_path_parity": (
            _distances_match(d_dir.distances, bf_dir.distances)
            and _distances_match(d_dir.distances, sc_dir)
        ),
        "undirected_mst_parity": (
            math.isclose(kr_undir.total_weight, pr_undir.total_weight, abs_tol=1e-9)
            and math.isclose(kr_undir.total_weight, sc_mst_undir, abs_tol=1e-9)
        ),
        "small_mst_brute_force_parity": (
            math.isclose(kr_small.total_weight, pr_small.total_weight, abs_tol=1e-9)
            and math.isclose(kr_small.total_weight, bf_mst_small, abs_tol=1e-9)
            and math.isclose(kr_small.total_weight, sc_mst_small, abs_tol=1e-9)
        ),
        "disconnected_forest_parity": math.isclose(
            kr_disc.total_weight, pr_disc.total_weight, abs_tol=1e-9
        ),
        "signed_bellman_ford_scipy_parity": _distances_match(
            bf_signed.distances, sc_signed
        ),
        "negative_cycle_detected": neg_cycle_detected,
        "scaling_suite_parity": scaling_suite_ok,
        "topological_sort_parity": topo_parity,
    }

    return {
        "metadata": {
            "spec_status": "UNVERIFIED_SPEC",
            "seed": int(base_seed),
            "child_seeds": child_seeds,
        },
        "oracle_checks": oracle_checks,
        "scaling_benchmarks": scaling_benchmarks,
        "fixtures": {
            "undirected_connected": {
                "num_nodes": g_undir.num_nodes,
                "num_edges": g_undir.num_edges,
                "components": comp_undir.to_dict(),
                "dijkstra": d_undir.to_dict(),
                "kruskal_mst": kr_undir.to_dict(),
                "prim_mst": pr_undir.to_dict(),
                "bfs": bfs(g_undir, 0).to_dict(),
                "dfs": dfs(g_undir, 0).to_dict(),
            },
            "directed_non_negative": {
                "num_nodes": g_dir.num_nodes,
                "num_edges": g_dir.num_edges,
                "dijkstra": d_dir.to_dict(),
                "bellman_ford": bf_dir.to_dict(),
                "bfs": bfs(g_dir, 0).to_dict(),
                "dfs": dfs(g_dir, 0).to_dict(),
            },
            "small_mst_oracle": {
                "num_nodes": g_small.num_nodes,
                "num_edges": g_small.num_edges,
                "kruskal_weight": float(kr_small.total_weight),
                "prim_weight": float(pr_small.total_weight),
                "brute_force_weight": float(bf_mst_small),
                "scipy_weight": float(sc_mst_small),
            },
            "disconnected_graph": {
                "num_nodes": g_disc.num_nodes,
                "num_edges": g_disc.num_edges,
                "components": comp_disc.to_dict(),
                "dijkstra_from_0": d_disc.to_dict(),
                "kruskal_forest": kr_disc.to_dict(),
                "prim_forest": pr_disc.to_dict(),
            },
            "signed_and_negative_cycle": {
                "signed_bellman_ford": bf_signed.to_dict(),
                "negative_cycle_detected": neg_cycle_detected,
                "negative_cycle_error": neg_cycle_msg,
            },
            "single_node": {
                "components": comp_single.to_dict(),
                "dijkstra": d_single.to_dict(),
                "kruskal_mst": kr_single.to_dict(),
            },
            "topological_sort": {
                "dag_6_node": topo_dag_cmp,
                "cyclic_4_node": topo_cyc_cmp,
            },
        },
    }
