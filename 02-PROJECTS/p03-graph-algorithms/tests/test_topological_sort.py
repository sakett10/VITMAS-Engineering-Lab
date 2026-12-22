"""Unit tests for topological sort (Kahn/BFS vs 3-color DFS) and Course Schedule #207/#210."""

from __future__ import annotations

import pytest

from p03_graph.algorithms import (
    can_finish_courses,
    compare_topological_sort_methods,
    find_course_order,
    topological_sort,
    topological_sort_dfs,
    topological_sort_kahn,
)
from p03_graph.graph import Graph


def _assert_valid_topo_order(graph: Graph, order: list[int]) -> None:
    assert len(order) == graph.num_nodes
    assert set(order) == set(range(graph.num_nodes))
    pos = {v: i for i, v in enumerate(order)}
    for u in range(graph.num_nodes):
        for v, _ in graph.neighbors(u):
            assert pos[u] < pos[v]


def test_topological_sort_dag_kahn_and_dfs() -> None:
    """Kahn/BFS and iterative 3-color DFS produce valid topological orders on DAGs."""
    dag = Graph(
        6,
        directed=True,
        edges=[(5, 2, 1.0), (5, 0, 1.0), (4, 0, 1.0), (4, 1, 1.0), (2, 3, 1.0), (3, 1, 1.0)],
    )
    kahn_res = topological_sort_kahn(dag)
    dfs_res = topological_sort_dfs(dag)
    assert kahn_res.has_cycle is False
    assert dfs_res.has_cycle is False
    _assert_valid_topo_order(dag, kahn_res.order)
    _assert_valid_topo_order(dag, dfs_res.order)

    cmp_res = compare_topological_sort_methods(dag)
    assert cmp_res["parity"] is True

    # Single-node and disconnected DAG
    single = Graph(1, directed=True)
    assert topological_sort(single, method="kahn").order == [0]
    assert topological_sort(single, method="dfs").order == [0]

    disc_dag = Graph(5, directed=True, edges=[(0, 1, 1.0), (2, 3, 1.0)])
    _assert_valid_topo_order(disc_dag, topological_sort(disc_dag, method="bfs").order)
    _assert_valid_topo_order(disc_dag, topological_sort(disc_dag, method="dfs").order)


def test_topological_sort_detects_cycles() -> None:
    """Both Kahn and DFS detect directed cycles and return empty orders."""
    cyc2 = Graph(2, directed=True, edges=[(0, 1, 1.0), (1, 0, 1.0)])
    cyc3 = Graph(5, directed=True, edges=[(0, 1, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 2, 1.0)])
    for g in (cyc2, cyc3):
        k_res = topological_sort_kahn(g)
        d_res = topological_sort_dfs(g)
        assert k_res.has_cycle is True and k_res.order == []
        assert d_res.has_cycle is True and d_res.order == []
        assert compare_topological_sort_methods(g)["parity"] is True


def test_leetcode_207_and_210_course_schedule() -> None:
    """Verify Course Schedule #207 and #210 including self-loops and duplicate edges."""
    for method in ("kahn", "dfs"):
        assert can_finish_courses(2, [(1, 0)], method=method) is True
        assert can_finish_courses(2, [(1, 0), (0, 1)], method=method) is False
        assert can_finish_courses(3, [(0, 0)], method=method) is False
        assert can_finish_courses(4, [(1, 0), (2, 0), (3, 1), (3, 2), (3, 1)], method=method) is True
        assert can_finish_courses(3, [], method=method) is True

        order = find_course_order(4, [(1, 0), (2, 0), (3, 1), (3, 2)], method=method)
        assert len(order) == 4 and set(order) == {0, 1, 2, 3}
        assert order.index(0) < order.index(1) < order.index(3)
        assert order.index(0) < order.index(2) < order.index(3)
        assert find_course_order(2, [(1, 0), (0, 1)], method=method) == []


def test_topological_sort_invalid_inputs() -> None:
    """Undirected graphs, bad methods, and invalid course counts raise ValueError."""
    undir = Graph(3, directed=False, edges=[(0, 1, 1.0)])
    with pytest.raises(ValueError):
        topological_sort_kahn(undir)
    with pytest.raises(ValueError):
        topological_sort_dfs(undir)
    with pytest.raises(ValueError):
        topological_sort(Graph(2, directed=True), method="unknown")
    with pytest.raises(ValueError):
        can_finish_courses(0, [])
    with pytest.raises(ValueError):
        can_finish_courses(2, [(0, 2)])
