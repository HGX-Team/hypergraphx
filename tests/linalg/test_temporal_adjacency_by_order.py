from hypergraphx import TemporalHypergraph
from hypergraphx.linalg.linalg import temporal_adjacency_matrix_by_order


def _temporal_hypergraph():
    hg = TemporalHypergraph()
    hg.add_edges([(1, 2), (1, 2, 3), (3, 4)], [1, 1, 2])
    return hg


def test_temporal_adjacency_matrix_by_order_without_mapping():
    """The default return_mapping=False returns only the matrices."""
    adjacency = temporal_adjacency_matrix_by_order(_temporal_hypergraph(), 1)

    assert set(adjacency) == {1, 2}
    assert adjacency[1].toarray().tolist() == [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    assert adjacency[2].toarray().tolist() == [[0, 1], [1, 0]]


def test_temporal_adjacency_matrix_by_order_with_mapping():
    adjacency, mapping = temporal_adjacency_matrix_by_order(
        _temporal_hypergraph(), 2, return_mapping=True
    )

    assert adjacency[1].toarray().tolist() == [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    assert adjacency[2].toarray().tolist() == [[0, 0], [0, 0]]
    assert mapping == {1: {0: 1, 1: 2, 2: 3}, 2: {0: 3, 1: 4}}
