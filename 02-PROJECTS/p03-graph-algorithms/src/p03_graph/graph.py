"""Validated directed/undirected weighted graph representation and SeedSequence generators."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


def validate_positive_int(name: str, value: object) -> int:
    """Validate that *value* is an integer >= 1 (explicitly rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    int_val = int(value)
    if int_val < 1:
        raise ValueError(f"{name} must be >= 1, got {int_val}")
    return int_val


def validate_non_negative_int(name: str, value: object) -> int:
    """Validate that *value* is an integer >= 0 (explicitly rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    int_val = int(value)
    if int_val < 0:
        raise ValueError(f"{name} must be >= 0, got {int_val}")
    return int_val


def validate_vertex(name: str, v: object, num_nodes: int) -> int:
    """Validate that *v* is an integer vertex index in [0, num_nodes)."""
    idx = validate_non_negative_int(name, v)
    if idx >= num_nodes:
        raise ValueError(f"{name} ({idx}) out of range [0, {num_nodes})")
    return idx


def validate_weight(weight: object) -> float:
    """Validate that *weight* is a finite real number (rejecting NaN, inf, bool)."""
    if isinstance(weight, bool) or not isinstance(weight, (int, float, np.number)):
        raise ValueError(f"weight must be a finite real number, got {weight!r}")
    val = float(weight)
    if not math.isfinite(val):
        raise ValueError(f"weight must be finite (not NaN/inf), got {val}")
    return val


@dataclass(frozen=True, order=True)
class Edge:
    """Weighted graph edge."""

    u: int
    v: int
    weight: float

    def to_dict(self) -> dict[str, int | float]:
        """Serialize edge to native Python types."""
        return {"u": int(self.u), "v": int(self.v), "weight": float(self.weight)}


class Graph:
    """Deterministic weighted directed or undirected graph without self-loops or multi-edges."""

    def __init__(
        self,
        num_nodes: int,
        directed: bool = False,
        edges: Iterable[tuple[int, int, float] | tuple[int, int]] = (),
    ) -> None:
        self._num_nodes = validate_positive_int("num_nodes", num_nodes)
        if not isinstance(directed, bool):
            raise ValueError(f"directed must be a bool, got {directed!r}")
        self._directed = directed
        self._adj: list[dict[int, float]] = [{} for _ in range(self._num_nodes)]
        self._num_edges = 0

        for item in edges:
            if len(item) == 2:
                u, v = item
                w = 1.0
            elif len(item) == 3:
                u, v, w = item
            else:
                raise ValueError(f"Edge tuple must have length 2 or 3, got {item!r}")
            self.add_edge(u, v, w)

    @property
    def num_nodes(self) -> int:
        return self._num_nodes

    @property
    def directed(self) -> bool:
        return self._directed

    @property
    def num_edges(self) -> int:
        return self._num_edges

    def add_edge(self, u: int, v: int, weight: float = 1.0) -> None:
        """Add an edge (u, v, weight), rejecting self-loops, duplicates, and invalid values."""
        src = validate_vertex("u", u, self._num_nodes)
        dst = validate_vertex("v", v, self._num_nodes)
        w = validate_weight(weight)
        if src == dst:
            raise ValueError(f"Self-loops are not allowed: ({src}, {dst})")
        if dst in self._adj[src]:
            raise ValueError(f"Duplicate/multi-edge not allowed: ({src}, {dst})")
        if not self._directed and src in self._adj[dst]:
            raise ValueError(f"Duplicate undirected edge not allowed: ({src}, {dst})")

        self._adj[src][dst] = w
        if not self._directed:
            self._adj[dst][src] = w
        self._num_edges += 1

    def has_edge(self, u: int, v: int) -> bool:
        """Return True if edge (u, v) exists."""
        src = validate_vertex("u", u, self._num_nodes)
        dst = validate_vertex("v", v, self._num_nodes)
        return dst in self._adj[src]

    def neighbors(self, u: int) -> list[tuple[int, float]]:
        """Return sorted (neighbor, weight) pairs for vertex *u*."""
        src = validate_vertex("u", u, self._num_nodes)
        return sorted(self._adj[src].items(), key=lambda pair: pair[0])

    def edges(self) -> list[Edge]:
        """Return canonically sorted list of Edge objects."""
        result: list[Edge] = []
        for u in range(self._num_nodes):
            for v, w in sorted(self._adj[u].items()):
                if self._directed or u < v:
                    result.append(Edge(u=u, v=v, weight=w))
        return result

    def has_negative_edges(self) -> bool:
        """Return True if any edge has weight < 0.0."""
        return any(w < 0.0 for adj_map in self._adj for w in adj_map.values())

    def to_dense_matrix(self, missing_value: float = math.inf) -> np.ndarray:
        """Return (V, V) dense adjacency matrix with *missing_value* for absent edges."""
        mat = np.full((self._num_nodes, self._num_nodes), missing_value, dtype=np.float64)
        np.fill_diagonal(mat, 0.0)
        for u in range(self._num_nodes):
            for v, w in self._adj[u].items():
                mat[u, v] = w
        return mat


def spawn_graph_rngs(
    seed: int, names: tuple[str, ...]
) -> tuple[dict[str, int], dict[str, np.random.Generator]]:
    """Spawn deterministic child generators and record child seeds via SeedSequence."""
    base_seed = validate_non_negative_int("seed", seed)
    if not names:
        raise ValueError("names must be a non-empty tuple")
    parent = np.random.SeedSequence(base_seed)
    children = parent.spawn(len(names))
    child_seeds: dict[str, int] = {}
    rngs: dict[str, np.random.Generator] = {}
    for name, child in zip(names, children, strict=True):
        child_seeds[name] = int(child.generate_state(1, dtype=np.uint64)[0])
        rngs[name] = np.random.default_rng(child)
    return child_seeds, rngs


def generate_random_graph(
    num_nodes: int,
    edge_prob: float,
    rng: np.random.Generator,
    *,
    directed: bool = False,
    weight_low: float = 1.0,
    weight_high: float = 10.0,
    ensure_connected: bool = False,
) -> Graph:
    """Generate a deterministic random weighted graph without self-loops or multi-edges."""
    n = validate_positive_int("num_nodes", num_nodes)
    if isinstance(edge_prob, bool) or not isinstance(edge_prob, (int, float, np.number)):
        raise ValueError(f"edge_prob must be in [0.0, 1.0], got {edge_prob!r}")
    p = float(edge_prob)
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"edge_prob must be in [0.0, 1.0], got {p}")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy.random.Generator")
    w_lo = validate_weight(weight_low)
    w_hi = validate_weight(weight_high)
    if w_lo > w_hi:
        raise ValueError(f"weight_low ({w_lo}) cannot exceed weight_high ({w_hi})")

    graph = Graph(n, directed=directed)

    def _sample_weight() -> float:
        return float(np.round(rng.uniform(w_lo, w_hi), 4))

    if ensure_connected and n > 1:
        perm = rng.permutation(n)
        for idx in range(1, n):
            u = int(perm[int(rng.integers(0, idx))])
            v = int(perm[idx])
            graph.add_edge(u, v, _sample_weight())

    for u in range(n):
        v_start = 0 if directed else u + 1
        for v in range(v_start, n):
            if u == v or graph.has_edge(u, v):
                continue
            if rng.random() < p:
                graph.add_edge(u, v, _sample_weight())

    return graph
