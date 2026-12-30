import numpy as np
import pytest
from scipy import sparse

from hypergraphx import Hypergraph
from hypergraphx.linalg.linalg import (
    adjacency_matrix,
    adjacency_matrix_by_order,
    laplacian_matrix_by_order,
)

# Fixture loaded_hypergraph defined inside the package-level conftest.py


########################################################################################
# method Hypergraph.adjacency_matrix
def test_adjacency_type(loaded_hypergraph: Hypergraph):
    adj = loaded_hypergraph.adjacency_matrix()
    assert isinstance(adj, sparse.csr_array)


def test_adjacency_shape(loaded_hypergraph: Hypergraph):
    N = loaded_hypergraph.num_nodes()
    adj = loaded_hypergraph.adjacency_matrix()
    assert adj.shape == (N, N)


def test_adjacency_is_symmetric(loaded_hypergraph: Hypergraph):
    adj = adjacency_matrix(loaded_hypergraph)
    assert not (adj != adj.transpose()).data.any()


def test_adjacency_diagonal_is_zero(loaded_hypergraph: Hypergraph):
    adj = adjacency_matrix(loaded_hypergraph)
    assert np.all(adj.diagonal() == 0)


def test_adjacency_from_dense_incidence(loaded_hypergraph: Hypergraph):
    N = loaded_hypergraph.num_nodes()
    dense_incidence = loaded_hypergraph.binary_incidence_matrix().todense()
    dense_incidence = dense_incidence.astype(np.int64)  # uint8 would overflow
    dense_adj = dense_incidence @ dense_incidence.transpose()
    dense_adj[np.arange(N), np.arange(N)] = 0  # set diagonal to 0

    sparse_adj = loaded_hypergraph.adjacency_matrix()

    assert np.all(dense_adj == sparse_adj.todense())


def test_adj_mapping_type(loaded_hypergraph: Hypergraph):
    _, mapping = loaded_hypergraph.adjacency_matrix(return_mapping=True)
    assert isinstance(mapping, dict)


def test_adj_mapping_has_values_only_nodes_in_hypergraph(loaded_hypergraph: Hypergraph):
    _, mapping = loaded_hypergraph.adjacency_matrix(return_mapping=True)
    assert set(mapping.values()).issubset(set(loaded_hypergraph.get_nodes()))


def test_adj_mapping_maps_back_all_and_only_nodes_in_hypergraph(
    loaded_hypergraph: Hypergraph,
):
    _, mapping = loaded_hypergraph.adjacency_matrix(return_mapping=True)
    back_mapped_nodes = {mapping[i] for i in range(loaded_hypergraph.num_nodes())}
    hypergraph_nodes = set(loaded_hypergraph.get_nodes())
    assert back_mapped_nodes == hypergraph_nodes


########################################################################################
# Method Hypergraph.dual_random_walk_adjacency
def test_rw_walk_adjacency_type(loaded_hypergraph: Hypergraph):
    adj = loaded_hypergraph.dual_random_walk_adjacency()
    assert isinstance(adj, sparse.csr_array)


def test_rw_walk_adjacency_shape(loaded_hypergraph: Hypergraph):
    adj = loaded_hypergraph.dual_random_walk_adjacency()
    E = loaded_hypergraph.num_edges()
    assert adj.shape == (E, E)


def test_rw_walk_adjacency_only_contains_ones(loaded_hypergraph: Hypergraph):
    adj = loaded_hypergraph.dual_random_walk_adjacency()
    assert np.all(adj.data == 1)


def test_rw_walk_adjacency_diagonal_is_one(loaded_hypergraph: Hypergraph):
    adj = loaded_hypergraph.dual_random_walk_adjacency()
    assert np.all(adj.diagonal() == 1)


def test_rw_walk_comparing_with_explicit_construction(loaded_hypergraph: Hypergraph):
    adj = loaded_hypergraph.dual_random_walk_adjacency()

    E = loaded_hypergraph.num_edges()
    explicit_adj = np.zeros((E, E))
    edge_sets = [set(edge) for edge in loaded_hypergraph.get_edges()]
    for i, e in enumerate(edge_sets):
        for j, f in enumerate(edge_sets):
            explicit_adj[i, j] = bool(e & f)

    assert np.all(adj.todense() == explicit_adj)


def test_rw_adj_mapping_type(loaded_hypergraph: Hypergraph):
    _, mapping = loaded_hypergraph.dual_random_walk_adjacency(return_mapping=True)
    assert isinstance(mapping, dict)


def test_rw_adj_mapping_has_values_only_edges_in_hypergraph(
    loaded_hypergraph: Hypergraph,
):
    _, mapping = loaded_hypergraph.dual_random_walk_adjacency(return_mapping=True)
    assert set(mapping.values()).issubset(set(loaded_hypergraph.get_edges()))


def test_rw_adj_mapping_maps_back_all_and_only_edges_in_hypergraph(
    loaded_hypergraph: Hypergraph,
):
    _, mapping = loaded_hypergraph.dual_random_walk_adjacency(return_mapping=True)
    back_mapped_edges = {mapping[i] for i in range(loaded_hypergraph.num_edges())}
    hypergraph_edges = set(loaded_hypergraph.get_edges())
    assert back_mapped_edges == hypergraph_edges


########################################################################################
# Counts that do not fit in the 8-bit integers of the incidence matrix


def test_adjacency_counts_above_255():
    hypergraph = Hypergraph([(0, 1, i) for i in range(2, 302)])
    adj = hypergraph.adjacency_matrix()
    assert adj[0, 1] == adj[1, 0] == 300
    assert adj[0, 2] == 1
    assert hypergraph.adjacency_factor(t=1)[0] == 300 + 300


def test_rw_adj_hyperedges_sharing_256_nodes():
    small, large = tuple(range(256)), tuple(range(257))
    adj = Hypergraph([small, large]).dual_random_walk_adjacency()
    assert np.array_equal(adj.todense(), np.ones((2, 2)))


def test_rw_adj_keeps_the_dtype_of_the_incidence_matrix():
    adj = Hypergraph([(0, 1), (1, 2)]).dual_random_walk_adjacency()
    assert adj.dtype == np.uint8


@pytest.mark.parametrize("weight", [np.uint8(1), np.int8(1), np.bool_(True)])
def test_matrices_by_order_with_narrow_integer_weights(weight):
    edges = [(0, 1, i) for i in range(2, 302)]
    hypergraph = Hypergraph(edges, weighted=True, weights=[weight] * 300)
    adj = adjacency_matrix_by_order(hypergraph, order=2)
    assert adj[0, 1] == adj[1, 0] == 300
    assert adj[0, 2] == 1

    laplacian = laplacian_matrix_by_order(hypergraph, order=2)
    assert laplacian[0, 0] == 300 * 3 - 300
    assert laplacian[0, 1] == laplacian[1, 0] == -300


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matrices_by_order_keep_floating_point_weights(dtype):
    weights = [dtype(0.5), dtype(1.5)]
    hypergraph = Hypergraph([(0, 1, 2), (0, 1, 3)], weighted=True, weights=weights)
    adj = adjacency_matrix_by_order(hypergraph, order=2)
    assert adj.dtype == dtype
    assert adj[0, 1] == 0.5**2 + 1.5**2

    laplacian = laplacian_matrix_by_order(hypergraph, order=2)
    assert laplacian[0, 1] == -(0.5**2 + 1.5**2)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize(
    "dtype, weight", [(np.uint32, 4_000_000_000), (np.uint64, 3_100_000_000)]
)
def test_matrices_by_order_preserve_large_unsigned_weights(fmt, dtype, weight):
    hypergraph = Hypergraph([(0, 1, 2)], weighted=True, weights=[dtype(weight)])
    expected = weight**2

    adj = adjacency_matrix_by_order(hypergraph, order=2, format=fmt)
    assert adj.dtype == np.uint64
    assert int(adj[0, 1]) == int(adj[1, 0]) == expected

    laplacian = laplacian_matrix_by_order(hypergraph, order=2, format=fmt)
    assert laplacian[0, 1] == laplacian[1, 0] == -float(expected)
