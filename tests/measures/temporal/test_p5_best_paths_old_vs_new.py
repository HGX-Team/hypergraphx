"""Tests for P5_calc_best_paths, comparing the current implementation with the
original.

For every (start node, reached node) pair, P5 needs the original person behind each
node label. The original found it by filtering the whole ``temp`` DataFrame
(``temp[temp["new-node"] == u]``) for every pair, so the cost grew with pairs x rows;
the current one builds a ``new-node -> OG-node`` dict once. ``_P5_calc_best_paths_old``
below is the original, copied verbatim (only renamed), so both versions can be
compared here: the tests check they return the same paths and that the new one is
faster (the speed test runs only with ``pytest -m speed``), and running this file as
a script prints a timing table:

    PYTHONPATH=. python tests/measures/temporal/test_p5_best_paths_old_vs_new.py
"""

import random
import time

import networkx as nx
import pandas as pd
import pytest

pytest.importorskip("tqdm")

from hypergraphx.measures.temporal.temporal_shortest_paths import (
    P4_calc_shortest_fastest_paths,
    P5_calc_best_paths,
    supra_adj,
    tqdm,  # used by the original P5 below
)


def _P5_calc_best_paths_old(
    start_node_labels, temp, sdict, fdict, integer_lbl_to_static_node_map
):
    """
    Calculate best paths by comparing fastest and shortest paths
    SQ_ARR is of the form:
    {person1: {person2: [(n1, n2, lenhoS, lenhoF, pathhoS, pathhoF), ...]}}
    where n1, n2 are (t, node) tuples
    n1 is the start node, n2 is the end node
    and lenhoS, lenhoF are the lengths of the shortest and fastest paths respectively
    and pathhoS, pathhoF are the shortest and fastest paths respectively

    Parameters
    ----------
    start_node_labels : list
        A list of node labels to start the paths from
    temp : pd.DataFrame
        A dataframe with columns ['OG-node', 'new-node'] mapping original node labels to new node labels
    sdict : dict
        A dictionary of {start_node: (lengths, paths)} for shortest paths
    fdict : dict
        A dictionary of {start_node: (lengths, paths)} for fastest paths
    integer_lbl_to_static_node_map : dict
        A dictionary mapping integer node labels to (time, node) tuples

    Returns
    -------
    SHORTEST_PATH_DATA : dict
        A dictionary of {person1: {person2: [(n1, n2, lenhoS, lenhoF, pathhoS, pathhoF), ...]}} representing the best paths
        where n1, n2 are (t, node) tuples
        n1 is the start node, n2 is the end node
        and lenhoS, lenhoF are the lengths of the shortest and fastest paths respectively
        and pathhoS, pathhoF are the shortest and fastest paths respectively


    """

    SHORTEST_PATH_DATA = dict()
    ctr = 0
    bigctr = 0
    for u, subdict in tqdm(sdict.items()):
        lengths, paths = subdict

        assert (
            u in start_node_labels
        ), "for the single_source_dijkstra algorithm, the nodes in the resulting dict MUST only be start_nodes"

        person1 = int(
            temp[temp["new-node"] == u]["OG-node"].values[0]
        )  # assert len(temp[temp['new-node']==u]
        for v, lenhoS in zip(lengths.keys(), lengths.values()):
            pathhoS = paths[v]
            person2 = int(
                temp[temp["new-node"] == v]["OG-node"].values[0]
            )  # assert len(temp[temp['new-node']==v]['OG-node'].values.tolist())==1

            if person1 == person2 or u == v:
                continue
            else:
                bigctr += 1

            lenhoF = fdict[u][0][v]
            pathhoF = fdict[u][1][v]

            assert len(pathhoF) >= len(
                pathhoS
            ), "the shortest path must be topologically shorter than the fastest path"

            if pathhoS != pathhoF:
                # print(f"S!=F for HO: {pathhoS} vs. {pathhoF}")
                ctr += 1

            # add to SHORTEST_PATH_DATA
            data = (
                integer_lbl_to_static_node_map[u],
                integer_lbl_to_static_node_map[v],
                lenhoS,
                lenhoF,
                pathhoS,
                pathhoF,
            )
            if person1 not in SHORTEST_PATH_DATA:
                SHORTEST_PATH_DATA[person1] = {person2: [data]}
            elif person2 not in SHORTEST_PATH_DATA[person1]:
                SHORTEST_PATH_DATA[person1][person2] = [data]
            else:
                SHORTEST_PATH_DATA[person1][person2].append(data)

    return SHORTEST_PATH_DATA


def _inputs(num_people, num_times, contacts_per_time, seed):
    """P5's inputs, built the way the library builds them: a random temporal contact
    network, its supra-adjacency graph relabelled to integers, the ``temp`` table of
    (time, person) -> label, and the shortest/fastest paths from P4."""
    r = random.Random(seed)
    people = list(range(num_people))
    times = list(range(num_times))
    network = {}
    for t in times:
        g = nx.Graph()
        g.add_nodes_from(r.sample(people, max(2, num_people // 2)))
        nodes = list(g.nodes)
        for _ in range(contacts_per_time):
            a, b = r.sample(nodes, 2)
            g.add_edge(a, b)
        network[t] = g
    supra = supra_adj(network, times, set(people), dataset="toy")
    label_of = {node: i for i, node in enumerate(supra.nodes)}
    gstatic = nx.relabel_nodes(supra, label_of)
    temp = pd.DataFrame(
        data=label_of.keys(), index=label_of.values(), columns=["times", "OG-node"]
    )
    temp["new-node"] = temp.index
    first = temp["times"].min()
    start = temp[temp["times"] == first]["new-node"].tolist()
    fdict, sdict = P4_calc_shortest_fastest_paths(start, gstatic, verbose=False)
    node_of = {i: node for node, i in label_of.items()}
    return start, temp, sdict, fdict, node_of


def _timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return time.perf_counter() - start, result


def _num_pairs(sdict):
    return sum(len(lengths) for lengths, _ in sdict.values())


# Both versions return the same paths.
@pytest.mark.parametrize("num_people, num_times", [(5, 3), (12, 6), (25, 10)])
@pytest.mark.parametrize("contacts_per_time", [1, 4, 12])
@pytest.mark.parametrize("seed", [0, 1])
def test_new_matches_old(num_people, num_times, contacts_per_time, seed):
    args = _inputs(num_people, num_times, contacts_per_time, seed)
    new = P5_calc_best_paths(*args)
    old = _P5_calc_best_paths_old(*args)
    assert new == old
    assert list(new) == list(old)  # same people, same order
    assert all(list(new[p]) == list(old[p]) for p in old)


def test_inputs_have_paths():
    # The comparison above only means something if there are paths between people.
    new = P5_calc_best_paths(*_inputs(25, 10, 12, seed=0))
    assert sum(len(v) for v in new.values()) > 100


def test_repeated_new_node_takes_first_row_like_old():
    # A new-node label listed twice: both versions use the first row's OG-node.
    temp = pd.DataFrame(
        {"times": [0, 1, 1, 0], "OG-node": [10, 20, 99, 30], "new-node": [0, 1, 1, 2]}
    )
    sdict = {0: ({0: 0, 1: 1, 2: 2}, {0: [0], 1: [0, 1], 2: [0, 1, 2]})}
    fdict = {0: ({0: 0, 1: 1, 2: 2}, {0: [0], 1: [0, 1], 2: [0, 1, 2]})}
    node_of = {0: (0, 10), 1: (1, 20), 2: (0, 30)}
    args = ([0], temp, sdict, fdict, node_of)
    new = P5_calc_best_paths(*args)
    assert new == _P5_calc_best_paths_old(*args)
    assert set(new[10]) == {20, 30}  # 20 from the first row, not 99


# Speed: both versions on the same input. A ratio, not a fixed time limit, so it
# holds on slow and fast machines alike.
SPEED_CASE = (60, 20, 20)  # people, times, contacts per time
SPEED_MIN = 20  # measured 140x on this case


def _speed(num_people, num_times, contacts_per_time):
    args = _inputs(num_people, num_times, contacts_per_time, seed=0)
    old_s, old = _timed(_P5_calc_best_paths_old, *args)
    new_s, new = _timed(P5_calc_best_paths, *args)
    assert new == old
    return old_s, new_s, len(args[1]), _num_pairs(args[2])


@pytest.mark.speed
def test_new_is_faster_than_old():
    old_s, new_s, rows, pairs = _speed(*SPEED_CASE)
    speedup = old_s / new_s
    print(
        f"{rows} rows, {pairs} pairs: old {old_s:.3f}s, new {new_s:.4f}s, {speedup:.0f}x"
    )
    assert (
        speedup > SPEED_MIN
    ), f"old {old_s:.3f}s, new {new_s:.4f}s: only {speedup:.1f}x"


if __name__ == "__main__":
    cases = [(10, 5, 4), (30, 10, 10), (60, 20, 20), (100, 30, 30)]
    print(
        f"{'people':>6} {'times':>5} {'rows':>6} {'pairs':>7} "
        f"{'old (s)':>8} {'new (s)':>8} {'speedup':>8}"
    )
    for people, num_times, contacts in cases:
        old_s, new_s, rows, pairs = _speed(people, num_times, contacts)
        print(
            f"{people:>6} {num_times:>5} {rows:>6} {pairs:>7} "
            f"{old_s:>8.3f} {new_s:>8.4f} {old_s / new_s:>7.0f}x"
        )
