"""Unit and oracle parity tests for P03 Graph Algorithm Laboratory."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from p03_graph.algorithms import (
    NegativeCycleError,
    bellman_ford,
    bfs,
    brute_force_mst_weight,
    connected_components,
    dfs,
    dijkstra,
    kruskal_mst,
    prim_mst,
    run_benchmark_suite,
    scipy_mst_weight,
    scipy_shortest_path_distances,
)
from p03_graph.cli import main
from p03_graph.graph import Graph, generate_random_graph, spawn_graph_rngs


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda: Graph(0),
        lambda: Graph(-3),
        lambda: Graph(True),  # type: ignore[arg-type]
        lambda: Graph(3, directed="yes"),  # type: ignore[arg-type]
        lambda: Graph(3, edges=[(0, 3, 1.0)]),  # out-of-range
        lambda: Graph(3, edges=[(-1, 1, 1.0)]),  # negative vertex
        lambda: Graph(3, edges=[(0, 0, 1.0)]),  # self-loop
        lambda: Graph(3, edges=[(0, 1, math.nan)]),  # NaN weight
        lambda: Graph(3, edges=[(0, 1, math.inf)]),  # +inf weight
        lambda: Graph(3, edges=[(0, 1, -math.inf)]),  # -inf weight
        lambda: Graph(3, edges=[(0, 1, True)]),  # type: ignore[list-item]
        lambda: Graph(3, directed=True, edges=[(0, 1, 1.0), (0, 1, 2.0)]),  # duplicate directed
        lambda: Graph(3, directed=False, edges=[(0, 1, 1.0), (1, 0, 2.0)]),  # duplicate undirected
        lambda: dijkstra(Graph(3, directed=True, edges=[(0, 1, -1.0)]), 0),
        lambda: connected_components(Graph(3, directed=True)),
        lambda: kruskal_mst(Graph(3, directed=True)),
        lambda: prim_mst(Graph(3, directed=True)),
        lambda: kruskal_mst(Graph(3, directed=False, edges=[(0, 1, 1.0)]), require_connected=True),
        lambda: prim_mst(Graph(3, directed=False, edges=[(0, 1, 1.0)]), require_connected=True),
        lambda: spawn_graph_rngs(-1, ("g",)),
        lambda: spawn_graph_rngs(True, ("g",)),  # type: ignore[arg-type]
        lambda: generate_random_graph(4, 1.2, np.random.default_rng(0)),
        lambda: generate_random_graph(4, 0.5, np.random.default_rng(0), weight_low=5.0, weight_high=1.0),
    ],
)
def test_invalid_graph_and_algorithm_inputs_raise_value_error(bad_call) -> None:
    """Malformed graphs, non-finite weights, and invalid calls raise ValueError."""
    with pytest.raises(ValueError):
        bad_call()


def test_shortest_path_oracle_parity_directed_and_undirected() -> None:
    """Dijkstra, Bellman-Ford, and SciPy shortest_path agree on non-negative graphs."""
    _, rngs = spawn_graph_rngs(42, ("undir", "dir"))
    g_undir = generate_random_graph(
        12, 0.4, rngs["undir"], directed=False, weight_low=0.0, weight_high=15.0, ensure_connected=True
    )
    g_dir = generate_random_graph(
        10, 0.4, rngs["dir"], directed=True, weight_low=0.5, weight_high=12.0, ensure_connected=True
    )

    for g in (g_undir, g_dir):
        d_res = dijkstra(g, 0)
        bf_res = bellman_ford(g, 0)
        sc_dist = scipy_shortest_path_distances(g, 0)

        for v in range(g.num_nodes):
            assert math.isclose(d_res.distances[v], bf_res.distances[v], rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(d_res.distances[v], sc_dist[v], rel_tol=1e-9, abs_tol=1e-9)
            path = d_res.reconstruct_path(v)
            assert path is not None and path[0] == 0 and path[-1] == v


def test_mst_oracle_parity_kruskal_prim_scipy_bruteforce() -> None:
    """Kruskal, Prim, SciPy MST, and brute-force oracle agree on small connected graphs."""
    _, rngs = spawn_graph_rngs(77, ("g6", "g7"))
    for n, rng in ((6, rngs["g6"]), (7, rngs["g7"])):
        g = generate_random_graph(
            n, 0.55, rng, directed=False, weight_low=1.0, weight_high=10.0, ensure_connected=True
        )
        kr = kruskal_mst(g, require_connected=True)
        pr = prim_mst(g, start=0, require_connected=True)
        bf_w = brute_force_mst_weight(g)
        sc_w = scipy_mst_weight(g)

        assert kr.is_spanning_tree is True
        assert pr.is_spanning_tree is True
        assert len(kr.edges) == n - 1
        assert len(pr.edges) == n - 1
        assert math.isclose(kr.total_weight, pr.total_weight, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(kr.total_weight, bf_w, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(kr.total_weight, sc_w, rel_tol=1e-9, abs_tol=1e-9)


def test_single_node_and_disconnected_edge_cases() -> None:
    """Verify single-node, zero-weight, and disconnected component edge cases."""
    g_single = Graph(1, directed=False)
    assert connected_components(g_single).components == [[0]]
    assert dijkstra(g_single, 0).distances == {0: 0.0}
    assert kruskal_mst(g_single, require_connected=True).total_weight == 0.0
    assert prim_mst(g_single, require_connected=True).total_weight == 0.0
    assert bfs(g_single, 0).visit_order == [0]
    assert dfs(g_single, 0).visit_order == [0]

    g_disc = Graph(
        7,
        directed=False,
        edges=[(0, 1, 0.0), (1, 2, 3.0), (0, 2, 5.0), (3, 4, 2.5)],
    )
    comps = connected_components(g_disc)
    assert comps.is_connected is False
    assert comps.components == [[0, 1, 2], [3, 4], [5], [6]]

    sp = dijkstra(g_disc, 0)
    assert sp.distances[1] == 0.0
    assert sp.distances[2] == 3.0
    assert math.isinf(sp.distances[3])
    assert sp.reconstruct_path(3) is None
    assert sp.unreachable_nodes == [3, 4, 5, 6]

    kr_f = kruskal_mst(g_disc, require_connected=False)
    pr_f = prim_mst(g_disc, require_connected=False)
    assert kr_f.is_spanning_tree is False
    assert kr_f.component_count == 4
    assert math.isclose(kr_f.total_weight, 5.5, abs_tol=1e-12)
    assert math.isclose(pr_f.total_weight, 5.5, abs_tol=1e-12)


def test_negative_weights_and_negative_cycle_guard() -> None:
    """Bellman-Ford handles signed DAGs and raises NegativeCycleError only when reachable."""
    # Signed graph without negative cycle
    g_signed = Graph(
        4,
        directed=True,
        edges=[(0, 1, 4.0), (0, 2, 5.0), (1, 2, -3.0), (2, 3, 2.0)],
    )
    bf = bellman_ford(g_signed, 0)
    sc = scipy_shortest_path_distances(g_signed, 0)
    assert bf.distances[2] == 1.0
    assert bf.distances[3] == 3.0
    assert math.isclose(bf.distances[3], sc[3], abs_tol=1e-9)

    # Reachable negative cycle
    g_cycle = Graph(
        4,
        directed=True,
        edges=[(0, 1, 1.0), (1, 2, -2.0), (2, 0, -1.0), (2, 3, 4.0)],
    )
    with pytest.raises(NegativeCycleError):
        bellman_ford(g_cycle, 0)

    # Unreachable negative cycle from source 0
    g_unreach_cycle = Graph(
        4,
        directed=True,
        edges=[(0, 1, 2.0), (2, 3, -1.0), (3, 2, -1.0)],
    )
    res = bellman_ford(g_unreach_cycle, 0)
    assert res.distances[1] == 2.0
    assert math.isinf(res.distances[2])


def test_determinism_and_cli_json_output(tmp_path: Path) -> None:
    """Identical seeds yield byte-identical CLI JSON; distinct seeds yield distinct graphs."""
    out_a = tmp_path / "run_a" / "summary.json"
    out_b = tmp_path / "run_b" / "summary.json"

    rc_a = main(["--seed", "42", "--output", str(out_a)])
    rc_b = main(["--seed", "42", "--output", str(out_b)])
    assert rc_a == 0
    assert rc_b == 0

    raw_a = out_a.read_text(encoding="utf-8")
    raw_b = out_b.read_text(encoding="utf-8")
    assert raw_a == raw_b

    payload = json.loads(raw_a)
    assert payload["metadata"]["spec_status"] == "UNVERIFIED_SPEC"
    assert all(val is True for val in payload["oracle_checks"].values())

    other = run_benchmark_suite(seed=99)
    assert payload["metadata"]["child_seeds"] != other["metadata"]["child_seeds"]
    assert payload["fixtures"]["small_mst_oracle"] != other["fixtures"]["small_mst_oracle"]
