"""Tests for HypergraphMT, comparing the current implementation with the original.

psiOmega[0] is updated node by node to stay equal to the column sums of u. The
original checked that with ``assert np.allclose(psiOmega[0], u.sum(axis=0))`` after
every node update, summing the whole N x K matrix each time (O(N^2 K) per pass over
the nodes); the current version checks it once per pass. It also tests isolated
nodes against a set instead of a list. And each node's incidence values, which the
original looked up in the sparse matrix for every node in every EM pass, are now
looked up once per fit (``incidence_per_node``). ``_HypergraphMTOld`` below is the
model with the three original methods, copied verbatim, so both versions can be
compared here:
the tests check they give identical results and that the new one is faster (the
speed test runs only with ``pytest -m speed``), and running this file as a script
prints a timing table:

    PYTHONPATH=. python tests/communities/test_hypergraph_mt_old_vs_new.py
"""

import random
import time
from typing import Optional

import numpy as np
import pytest

from hypergraphx import Hypergraph
from hypergraphx.communities.hypergraph_mt.model import HypergraphMT, _log


class _HypergraphMTOld(HypergraphMT):
    """HypergraphMT with the original methods, verbatim."""

    def _initial_update_u_psi(self, r: int):
        """First update of the matrices u, psiOmega and psiBarOmega."""
        self.u = np.copy(self.u0_dummy)
        self.u_old = np.copy(self.u0_dummy)

        for i in range(self.N):
            self._update_psiBarOmega(i)

            if i not in self.isolates:
                self.u[i] = self.u0_current_real_t0[i]
                self.u[i] /= self.u[i].sum()
                low_values_indices = (
                    self.u[i] < self.min_value_par
                )  # values are too low
                self.u[i][low_values_indices] = 0.0  # and set to 0.
            else:
                self.u[i] = np.zeros(self.K)

            self._update_psiOmega(i=i, r=r)

            self.u_old[i] = np.copy(self.u[i])

    def _update_psiOmega(
        self, i: int, r: Optional[int] = None, ks: Optional[int] = None
    ) -> None:
        """Update psiOmega matrix.

        Parameters
        ----------
        i: row index.
        r: number of realization.
        ks: column index.
        """
        if ks is None:
            self.psiOmega[0] = self.psiOmega[0] + (self.u[i] - self.u_old[i])
            assert np.allclose(self.psiOmega[0], self.u.sum(axis=0))
            for d in range(1, self.D):
                self.psiOmega[d] = (
                    self.psiOmega[d]
                    + (self.u[i] - self.u_old[i]) * self.psiBarOmega[d - 1]
                )
        else:
            self.psiOmega[0][ks] = self.psiOmega[0][ks] + (
                self.u[i][ks] - self.u_old[i][ks]
            )
            assert np.allclose(self.psiOmega[0], self.u.sum(axis=0))
            for d in range(1, self.D):
                self.psiOmega[d][ks] = (
                    self.psiOmega[d][ks]
                    + (self.u[i][ks] - self.u_old[i][ks]) * self.psiBarOmega[d - 1][ks]
                )

        tmpMask = self.psiOmega[d] < 0
        if np.sum(tmpMask) > 0:
            if (abs(self.psiOmega[d][tmpMask]) < 1e-3).all():
                self.psiOmega[d][tmpMask] = np.zeros_like(self.psiOmega[d][tmpMask])

        # Perform a check.
        if r == 0:
            if np.sum(self.psiOmega < 0) > 0:
                tmpMask = self.psiOmega < 0
                tmpMask2 = np.logical_and(tmpMask, abs(self.psiOmega) < 1e-3)
                self.psiOmega[tmpMask2] = abs(self.psiOmega[tmpMask2])
                tmpMask = self.psiOmega < 0
                if tmpMask.sum() > 0:
                    _log("psiOmega", self.psiOmega[tmpMask])
                    _log(np.where(tmpMask))
                _log("i=", i, self.hye_per_node[i])

    def _update_u(self) -> None:
        """Update membership matrix u. It is parallel for all the k of a node, but sequential in nodes (with random
        permutation of the nodes).
        """
        perm = self.prng.permutation(range(self.N))
        for i in perm:
            ks = np.where(self.u[i] > self.min_value_par)[0]
            if ks.shape[0] != 0:
                success = self._update_psiBarOmega(i, ks=ks)
                if success:
                    u_tmp = np.einsum(
                        "I,Ik->k",
                        self.incidence[[i], self.hye_per_node[i]],
                        self.rho[self.hye_per_node[i]][:, ks],
                    )
                    u_tmp_den = self.gammaU + np.sum(
                        self.w[:, ks] * self.psiBarOmega[:-1, ks], axis=0
                    )  # sum over d

                    if self.normalizeU:
                        low_values_indices = (u_tmp / u_tmp_den) < self.min_value_par
                        u_tmp[low_values_indices] = 0

                        lambda_i = self.enforce_constraint_u(u_tmp, u_tmp_den)
                        self.u[i, ks] = u_tmp / (lambda_i + u_tmp_den)
                    else:
                        self.u[i, ks] = u_tmp / u_tmp_den

                    self.check_u(i, ks)

                    low_values_indices = (
                        self.u[i] < self.min_value_par
                    )  # values are too low
                    self.u[i][low_values_indices] = 0  # and set to 0.

                    high_values_indices = (
                        self.u[i] > self.max_value_par
                    )  # values are too high
                    self.u[i][high_values_indices] = 1e2  # and set to 100.

                    self._update_psiOmega(i=i, ks=ks)
            self.u_old[i] = np.copy(self.u[i])
            # dist_u = np.amax(abs(self.u - self.u_old))


def _random_hypergraph(n, seed, isolated=0):
    r = random.Random(seed)
    h = Hypergraph(
        [tuple(r.sample(range(n), r.choice((2, 3, 4)))) for _ in range(3 * n)]
    )
    h.add_nodes(range(n, n + isolated))
    return h


def _fit(cls, h, **kwargs):
    fit_args = {k: kwargs.pop(k) for k in ("K", "seed", "normalizeU", "baseline_r0")}
    model = cls(verbose=False, **kwargs)
    start = time.perf_counter()
    u, w, maxL = model.fit(h, **fit_args)
    return time.perf_counter() - start, (u, w, maxL)


def _assert_same(new, old):
    for a, b in zip(new, old):
        np.testing.assert_array_equal(a, b)  # bit for bit


def _both(h, **kwargs):
    _, new = _fit(HypergraphMT, h, **dict(kwargs))
    _, old = _fit(_HypergraphMTOld, h, **dict(kwargs))
    return new, old


# Both versions give identical results. The changed code is the EM passes, which run
# the same from any starting point, so these tests start from a random u
# (baseline_r0=False). The spectral clustering start needs scikit-learn, an optional
# dependency: only test_new_matches_old_options covers it, and skips without it.
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("K", [2, 3, 5])
def test_new_matches_old(seed, K):
    h = _random_hypergraph(150, seed)
    new, old = _both(
        h,
        K=K,
        seed=seed,
        normalizeU=False,
        baseline_r0=False,
        n_realizations=2,
        max_iter=20,
    )
    _assert_same(new, old)


@pytest.mark.parametrize("normalizeU", [False, True])
@pytest.mark.parametrize("baseline_r0", [False, True])
def test_new_matches_old_options(normalizeU, baseline_r0):
    if baseline_r0:
        pytest.importorskip(
            "sklearn",
            reason="HySC requires scikit-learn; skip when optional dependency is missing.",
        )
    h = _random_hypergraph(120, seed=5)
    new, old = _both(
        h,
        K=3,
        seed=4,
        normalizeU=normalizeU,
        baseline_r0=baseline_r0,
        n_realizations=2,
        max_iter=15,
    )
    _assert_same(new, old)


def test_new_matches_old_with_isolated_nodes():
    # Isolated nodes take the other branch of the initial update.
    h = _random_hypergraph(100, seed=6, isolated=15)
    new, old = _both(
        h,
        K=3,
        seed=1,
        normalizeU=False,
        baseline_r0=False,
        n_realizations=1,
        max_iter=20,
    )
    _assert_same(new, old)


def test_new_matches_old_weighted_with_zero_weights():
    # Weighted incidence values, including edges of weight 0, go through the
    # precomputed incidence_per_node.
    r = random.Random(8)
    edges = list(
        {tuple(sorted(r.sample(range(100), r.choice((2, 3, 4))))) for _ in range(300)}
    )
    h = Hypergraph(
        edges, weighted=True, weights=[r.choice((0, 1, 2, 5)) for _ in edges]
    )
    new, old = _both(
        h,
        K=3,
        seed=2,
        normalizeU=False,
        baseline_r0=False,
        n_realizations=2,
        max_iter=20,
    )
    _assert_same(new, old)


def test_check_still_catches_a_broken_invariant():
    # The once-per-pass check must still fail if psiOmega[0] drifts from u's sums.
    model = HypergraphMT(n_realizations=1, max_iter=1, verbose=False)
    model.fit(_random_hypergraph(50, seed=0), K=2, seed=0, baseline_r0=False)
    model.psiOmega[0] += 1.0
    with pytest.raises(AssertionError):
        model._check_psiOmega_sums()


# Speed: both versions on the same input. baseline_r0=False skips the spectral
# clustering start (a dense O(N^3) eigendecomposition, the same in both versions),
# so the timing is the EM passes the change is about.
def _speed(n, max_iter=5):
    h = _random_hypergraph(n, seed=0)
    kwargs = dict(
        K=3,
        seed=0,
        normalizeU=False,
        baseline_r0=False,
        n_realizations=1,
        max_iter=max_iter,
    )
    old_s, old = _fit(_HypergraphMTOld, h, **dict(kwargs))
    new_s, new = _fit(HypergraphMT, h, **dict(kwargs))
    _assert_same(new, old)
    return old_s, new_s


# Measured 2.0x at 1000 nodes, 2.6x at 4000, 4.7x at 16000. Of that, looking up the
# incidence values once per fit gives a steady ~1.4x; checking psiOmega once per pass
# gives the part that grows with n (the old check cost O(N K) per node). 2.0x at 4000
# fails if either of the two is lost (the check alone gave 1.8x, the lookup alone less).
@pytest.mark.speed
def test_new_is_faster_than_old():
    n = 4000
    old_s, new_s = _speed(n)
    speedup = old_s / new_s
    print(f"n={n}: old {old_s:.2f}s, new {new_s:.2f}s, {speedup:.2f}x")
    assert speedup > 2.0, f"old {old_s:.2f}s, new {new_s:.2f}s: only {speedup:.2f}x"


if __name__ == "__main__":
    import sys

    sizes = [int(a) for a in sys.argv[1:]] or [1000, 2000, 4000, 8000]
    print(f"{'nodes':>6} {'old (s)':>9} {'new (s)':>9} {'speedup':>8}")
    for n in sizes:
        old_s, new_s = _speed(n)
        print(f"{n:>6} {old_s:>9.2f} {new_s:>9.2f} {old_s / new_s:>7.2f}x")
