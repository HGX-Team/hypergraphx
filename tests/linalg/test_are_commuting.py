from hypergraphx import Hypergraph
from hypergraphx.linalg.linalg import are_commuting, laplacian_matrices_all_orders


def _laplacians(edges):
    laplacians = laplacian_matrices_all_orders(Hypergraph(edges))
    return [laplacians[order] for order in sorted(laplacians)]


def test_are_commuting_true_for_commuting_laplacians():
    # On the complete hypergraph both Laplacians are 3 * I - J, so they commute.
    laplacians = _laplacians([(0, 1), (1, 2), (0, 2), (0, 1, 2)])
    assert are_commuting(laplacians, verbose=False) is True


def test_are_commuting_false_for_non_commuting_laplacians():
    laplacians = _laplacians([(0, 1), (1, 2), (2, 3), (0, 1, 2)])
    commutator = laplacians[0] @ laplacians[1] - laplacians[1] @ laplacians[0]
    assert commutator.count_nonzero() > 0
    assert are_commuting(laplacians, verbose=False) is False
