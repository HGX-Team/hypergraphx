"""Tests for adjacency_factor, comparing the current implementation with the original.

The original version looked up all N^2 entries of the sparse adjacency matrix one by
one; the current one walks only the stored nonzeros. ``_adjacency_factor_old`` below
is that original, copied verbatim, so both versions can be compared here: the tests
check they agree and that the new one is faster (the speed test runs only with
``pytest -m speed``), and running this file as a script prints a timing table:

    PYTHONPATH=. python tests/linalg/test_adjacency_factor.py [sizes...]
"""

import random
import time
from collections import Counter
from itertools import combinations

import pytest

from hypergraphx import Hypergraph, TemporalHypergraph
from hypergraphx.linalg.linalg import adjacency_factor

EDGE_SIZE_MIXES = {
    "pairs": (2,),
    "triples": (3,),
    "mixed": (2, 3, 4),
    "large": (5, 8, 12),
}
OLD_VS_NEW_SIZES = [10, 50, 100, 300]  # the old version is too slow beyond this
LARGE_SIZES = [1000, 3000]  # checked against the independent reference instead


def _adjacency_factor_old(hypergraph, t=0):
    """The original adjacency_factor, verbatim: N^2 sparse element lookups."""
    if isinstance(hypergraph, Hypergraph):
        matrix, mapping = hypergraph.adjacency_matrix(return_mapping=True)
    elif isinstance(hypergraph, TemporalHypergraph):
        matrix, mapping = hypergraph.annealed_adjacency_matrix(return_mapping=True)
    else:
        raise ValueError("An Hypergraph or Temporal Hypergraph must be provided.")
    new_mapping = dict()
    for k, v in mapping.items():
        new_mapping[v] = k
    mapping = new_mapping
    res = dict()
    for node1 in hypergraph.get_nodes():
        res[node1] = 0
        for node2 in hypergraph.get_nodes():
            if node1 != node2:
                try:
                    val = round(float(matrix[mapping[node1], mapping[node2]]), 3)
                except IndexError:
                    val = round(float(matrix[mapping[node2], mapping[node1]]), 3)
                if val != 0:
                    res[node1] += val**t
    return res


IMPLEMENTATIONS = pytest.mark.parametrize(
    "impl", [adjacency_factor, _adjacency_factor_old], ids=["new", "old"]
)


def _reference(nodes, edges, t, scale=1.0):
    """adjacency_factor computed straight from the hyperedges, without any matrix."""
    shared = Counter()
    for edge in edges:
        for a, b in combinations(set(edge), 2):
            shared[a, b] += 1
            shared[b, a] += 1
    res = {node: 0 for node in nodes}
    for (a, _), count in shared.items():
        val = round(count / scale, 3)
        if val != 0:
            res[a] += val**t
    return res


def _random_hypergraph(n, edge_sizes, seed, num_edges=None):
    r = random.Random(seed)
    num_edges = 4 * n if num_edges is None else num_edges
    sizes = [s for s in edge_sizes if s <= n]
    return Hypergraph(
        [tuple(r.sample(range(n), r.choice(sizes))) for _ in range(num_edges)]
    )


def _random_temporal(n, num_times, seed):
    # Times are spread with gaps (not 0..T-1); 7 times makes values like 1/7 that
    # exercise the rounding to 3 decimals.
    r = random.Random(seed)
    times = r.sample(range(1_000), num_times)
    th = TemporalHypergraph()
    for _ in range(3 * n):
        edge = tuple(sorted(r.sample(range(n), r.choice((2, 3)))))
        th.add_edge(edge, time=r.choice(times))
    return th


def _timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return time.perf_counter() - start, result


def _assert_same(new, old):
    assert list(new) == list(old)  # same nodes, same order
    assert new == pytest.approx(old)


# Small, hand-checked cases, run on both versions.
@IMPLEMENTATIONS
def test_hand_checked_hypergraph(impl):
    # Shared hyperedges: a-b 2, a-c 1, b-c 1, c-d 1; e is isolated.
    h = Hypergraph([("a", "b"), ("a", "b", "c"), ("c", "d")])
    h.add_node("e")
    # t=0 counts neighbours, t=1 sums shared hyperedges, t=2 sums their squares.
    assert impl(h, 0) == {"a": 2, "b": 2, "c": 3, "d": 1, "e": 0}
    assert impl(h, 1) == {"a": 3, "b": 3, "c": 3, "d": 1, "e": 0}
    assert impl(h, 2) == {"a": 5, "b": 5, "c": 3, "d": 1, "e": 0}


@IMPLEMENTATIONS
def test_hand_checked_temporal(impl):
    # Two times: the 0-1 pair meets twice, 1-2 once; values are averaged over times.
    th = TemporalHypergraph()
    th.add_edge((0, 1), time=0)
    th.add_edge((0, 1), time=1)
    th.add_edge((1, 2), time=1)
    assert impl(th, 1) == pytest.approx({0: 1.0, 1: 1.5, 2: 0.5})


# Edge cases, run on both versions.
@IMPLEMENTATIONS
def test_empty(impl):
    assert impl(Hypergraph(), 1) == {}
    assert impl(TemporalHypergraph(), 1) == {}


@IMPLEMENTATIONS
def test_only_isolated_nodes(impl):
    h = Hypergraph()
    h.add_nodes([1, 2, 3])
    assert impl(h, 0) == {1: 0, 2: 0, 3: 0}


@IMPLEMENTATIONS
def test_complete_graph(impl):
    n = 60
    h = Hypergraph(list(combinations(range(n), 2)))
    assert impl(h, 0) == {i: n - 1 for i in range(n)}
    assert impl(h, 1) == {i: n - 1 for i in range(n)}


@IMPLEMENTATIONS
def test_single_huge_hyperedge(impl):
    h = Hypergraph([tuple(range(200))])
    assert impl(h, 1) == {i: 199 for i in range(200)}


@IMPLEMENTATIONS
def test_ignores_weights(impl):
    # adjacency_matrix counts shared hyperedges, not their weights.
    edges = [(0, 1), (0, 1, 2)]
    weighted = Hypergraph(edges, weighted=True, weights=[5, 7])
    for t in (0, 1, 2):
        assert impl(weighted, t) == impl(Hypergraph(edges), t)
    # 0 shares 2 hyperedges with 1 and 1 with 2.
    assert impl(weighted, 1) == {0: 3, 1: 3, 2: 2}


@pytest.mark.parametrize(
    "labels",
    [
        [f"n{i}" for i in range(300)],  # strings
        [i * 1_000_003 for i in range(300)],  # sparse, non-contiguous integers
    ],
    ids=["strings", "sparse-ints"],
)
def test_non_index_labels_new_matches_old(labels):
    r = random.Random(3)
    h = Hypergraph([tuple(r.sample(labels, r.choice((2, 3, 4)))) for _ in range(1200)])
    h.add_nodes(["isolated"] if isinstance(labels[0], str) else [-1])
    for t in (0, 1, 2):
        _assert_same(adjacency_factor(h, t), _adjacency_factor_old(h, t))


# New vs old on random hypergraphs.
@pytest.mark.parametrize("n", OLD_VS_NEW_SIZES)
@pytest.mark.parametrize("mix", list(EDGE_SIZE_MIXES))
@pytest.mark.parametrize("t", [0, 1, 2, 3])
def test_new_matches_old(n, mix, t):
    h = _random_hypergraph(n, EDGE_SIZE_MIXES[mix], seed=n * 31 + t)
    _assert_same(adjacency_factor(h, t), _adjacency_factor_old(h, t))


@pytest.mark.parametrize("n", OLD_VS_NEW_SIZES)
@pytest.mark.parametrize("density", [0.5, 2, 8])
def test_new_matches_old_by_density(n, density):
    h = _random_hypergraph(n, (2, 3, 4), seed=n, num_edges=int(density * n))
    _assert_same(adjacency_factor(h, 1), _adjacency_factor_old(h, 1))


@pytest.mark.parametrize("n", OLD_VS_NEW_SIZES)
@pytest.mark.parametrize("num_times", [1, 3, 7, 10])
@pytest.mark.parametrize("t", [0, 1, 2])
def test_new_matches_old_temporal(n, num_times, t):
    th = _random_temporal(n, num_times, seed=n * 7 + num_times)
    _assert_same(adjacency_factor(th, t), _adjacency_factor_old(th, t))


# Sizes where the old version is too slow: against the independent reference.
@pytest.mark.parametrize("n", LARGE_SIZES)
@pytest.mark.parametrize("mix", list(EDGE_SIZE_MIXES))
@pytest.mark.parametrize("t", [0, 1, 2])
def test_large_matches_reference(n, mix, t):
    h = _random_hypergraph(n, EDGE_SIZE_MIXES[mix], seed=n * 31 + t)
    expected = _reference(h.get_nodes(), h.get_edges(), t)
    assert adjacency_factor(h, t) == pytest.approx(expected)


@pytest.mark.parametrize("n", LARGE_SIZES)
@pytest.mark.parametrize("num_times", [1, 7])
def test_large_temporal_matches_reference(n, num_times):
    th = _random_temporal(n, num_times, seed=n * 7 + num_times)
    edges = [edge for _, edge in th.get_edges()]
    scale = len(set(th.get_times()))
    expected = _reference(th.get_nodes(), edges, 1, scale=scale)
    assert adjacency_factor(th, 1) == pytest.approx(expected)


# Speed: both versions on the same hypergraph. A ratio, not a fixed time limit, so
# it holds on slow and fast machines alike. Measured ~100x at n=300, ~375x at 1000.
@pytest.mark.speed
@pytest.mark.parametrize("n", [300, 1000])
def test_new_is_faster_than_old(n):
    h = _random_hypergraph(n, (2, 3, 4), seed=0)
    old_s, old_res = _timed(_adjacency_factor_old, h, 1)
    new_s, new_res = _timed(adjacency_factor, h, 1)
    _assert_same(new_res, old_res)
    speedup = old_s / new_s
    print(f"n={n}: old {old_s:.3f}s, new {new_s:.4f}s, {speedup:.0f}x")
    assert speedup > 10, f"old {old_s:.3f}s, new {new_s:.4f}s: only {speedup:.1f}x"


if __name__ == "__main__":
    import sys

    sizes = [int(a) for a in sys.argv[1:]] or [100, 300, 1000]
    print(f"{'nodes':>6} {'edges':>6} {'old (s)':>9} {'new (s)':>9} {'speedup':>8}")
    for n in sizes:
        h = _random_hypergraph(n, (2, 3, 4), seed=0)
        old_s, old_res = _timed(_adjacency_factor_old, h, 1)
        new_s, new_res = _timed(adjacency_factor, h, 1)
        _assert_same(new_res, old_res)
        print(
            f"{n:>6} {h.num_edges():>6} {old_s:>9.3f} {new_s:>9.4f} "
            f"{old_s / new_s:>7.0f}x"
        )
