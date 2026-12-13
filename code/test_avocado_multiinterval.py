"""
Tests for avocado_multiinterval.py

Strategy: validate the cheap production primitives against fully independent
brute-force oracles on random small-K distributions (K <= 12, per the project
convention that every non-trivial algorithm has a brute-force oracle tested up
to K~12).

Checks:
  1. highest_density_set length == brute_min_subset_cardinality (i.e. greedy
     by descending probability really is the global minimum-cardinality subset
     for a mass target).
  2. Vectorised hd_batch / single_batch agree with the scalar reference impls.
  3. best_single_interval is the true shortest contiguous interval (vs a naive
     all-intervals enumeration).
  4. best_two_interval_brute <= best_single_interval and never under-shoots a
     brute over-all-{1,2}-interval enumeration; and L2 == Linf whenever the
     density set has exactly 2 intervals.

Run:  python test_avocado_multiinterval.py
"""

from __future__ import annotations
from itertools import combinations
import numpy as np

from avocado_multiinterval import (
    highest_density_set,
    best_single_interval,
    best_two_interval_brute,
    brute_min_subset_cardinality,
    count_intervals,
    hd_batch,
    single_batch,
    EPS,
)


def random_p(rng, K):
    """A random distribution; mix of smooth and spiky to stress multi-interval."""
    style = rng.integers(0, 3)
    if style == 0:
        x = rng.random(K)
    elif style == 1:
        # two bumps -> encourages disjoint optima
        grid = np.arange(K)
        c1, c2 = rng.integers(0, K, size=2)
        x = (np.exp(-0.5 * ((grid - c1) / 1.5) ** 2)
             + rng.random() * np.exp(-0.5 * ((grid - c2) / 1.5) ** 2)
             + 0.01 * rng.random(K))
    else:
        x = rng.random(K) ** 4  # spiky
    return x / x.sum()


def brute_single_all(p, tau):
    """Naive shortest interval via full O(K^2) enumeration (independent of the
    early-break version in the module)."""
    K = len(p)
    best = K + 1
    for i in range(K):
        for j in range(i, K):
            if p[i:j + 1].sum() >= tau - EPS:
                best = min(best, j - i + 1)
    return best


def brute_two_all(p, tau):
    """Min total length over all subsets that form <= 2 disjoint intervals."""
    K = len(p)
    best = brute_single_all(p, tau)
    for i1 in range(K):
        for j1 in range(i1, K):
            m1 = p[i1:j1 + 1].sum()
            l1 = j1 - i1 + 1
            for i2 in range(j1 + 2, K):
                for j2 in range(i2, K):
                    if m1 + p[i2:j2 + 1].sum() >= tau - EPS:
                        best = min(best, l1 + (j2 - i2 + 1))
    return best


def test_highest_density_is_min_cardinality():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        K = int(rng.integers(3, 13))
        p = random_p(rng, K)
        tau = float(rng.uniform(0.5, 0.99))
        _, length, n_int, mass = highest_density_set(p, tau)
        assert mass >= tau - EPS, f"mass {mass} < tau {tau}"
        oracle = brute_min_subset_cardinality(p, tau)
        assert length == oracle, f"hd len {length} != oracle {oracle} (K={K}, tau={tau})"
    print("  [ok] highest_density_set == global min-cardinality subset")


def test_single_interval():
    rng = np.random.default_rng(2)
    for _ in range(3000):
        K = int(rng.integers(3, 13))
        p = random_p(rng, K)
        tau = float(rng.uniform(0.5, 0.99))
        _, L, m = best_single_interval(p, tau)
        assert m >= tau - EPS
        assert L == brute_single_all(p, tau)
    print("  [ok] best_single_interval == brute over all intervals")


def test_two_interval():
    rng = np.random.default_rng(3)
    for _ in range(2000):
        K = int(rng.integers(3, 13))
        p = random_p(rng, K)
        tau = float(rng.uniform(0.5, 0.99))
        l2, _ = best_two_interval_brute(p, tau)
        assert l2 == brute_two_all(p, tau)
        _, l1, _ = best_single_interval(p, tau)
        assert l2 <= l1
        labs, linf, n_int, _ = highest_density_set(p, tau)
        # Linf is the unconstrained optimum, so M=2 can only be >= it.
        assert l2 >= linf
        # If the density set is exactly 2 intervals, M=2 reaches it exactly.
        if n_int == 2:
            assert l2 == linf, f"n_int==2 but L2 {l2} != Linf {linf}"
    print("  [ok] best_two_interval matches brute; L2==Linf when n_int==2")


def test_count_intervals():
    assert count_intervals([]) == 0
    assert count_intervals([3]) == 1
    assert count_intervals([0, 1, 2]) == 1
    assert count_intervals([0, 2]) == 2
    assert count_intervals([0, 1, 4, 5, 9]) == 3
    print("  [ok] count_intervals")


def test_vectorised_matches_scalar():
    rng = np.random.default_rng(4)
    for tau in [0.5, 0.8, 0.9, 0.95]:
        K = int(rng.integers(5, 20))
        P = np.stack([random_p(rng, K) for _ in range(400)])
        Lb, nb, mb = hd_batch(P, tau)
        sb = single_batch(P, tau)
        for i in range(P.shape[0]):
            _, l, n, m = highest_density_set(P[i], tau)
            assert Lb[i] == l, f"hd len mismatch {Lb[i]} vs {l}"
            assert nb[i] == n, f"n_int mismatch {nb[i]} vs {n}"
            assert abs(mb[i] - m) < 1e-9
            _, ls, _ = best_single_interval(P[i], tau)
            assert sb[i] == ls, f"single mismatch {sb[i]} vs {ls}"
    print("  [ok] hd_batch / single_batch == scalar references")


if __name__ == "__main__":
    print("Running avocado_multiinterval tests ...")
    test_count_intervals()
    test_highest_density_is_min_cardinality()
    test_single_interval()
    test_two_interval()
    test_vectorised_matches_scalar()
    print("ALL TESTS PASSED")
