"""
Tests for projection.py against a brute-force minimal-superset oracle.

Coverage:
  1. project_to_budget yields <= M_out components and is a SUPERSET of C
     (coverage-preserving).
  2. Its cardinality equals the brute-force minimum-cardinality superset with
     <= M_out components (Proposition 2), for random C, K <= 12.
  3. Idempotence: projecting when already within budget is a no-op.

Run:  python test_projection.py
"""

from __future__ import annotations
import numpy as np

from projection import components, project_to_budget, brute_min_superset


def random_C(rng, K):
    """A random non-empty 1-indexed label subset."""
    while True:
        mask = rng.random(K) < rng.uniform(0.2, 0.7)
        C = [i + 1 for i in range(K) if mask[i]]
        if C:
            return C


def test_superset_and_budget():
    rng = np.random.default_rng(20)
    for _ in range(3000):
        K = int(rng.integers(3, 13))
        C = random_C(rng, K)
        M_out = int(rng.integers(1, 4))
        P = project_to_budget(C, M_out)
        assert set(C).issubset(set(P)), "projection is not a superset"
        assert len(components(P)) <= M_out, "projection exceeds M_out components"
    print("  [ok] projection is a superset within the component budget")


def test_minimum_cardinality():
    rng = np.random.default_rng(21)
    for _ in range(2500):
        K = int(rng.integers(3, 13))
        C = random_C(rng, K)
        M_out = int(rng.integers(1, 4))
        P = project_to_budget(C, M_out)
        opt = brute_min_superset(C, M_out, K)
        assert len(P) == opt, (
            f"non-minimal: got |P|={len(P)} opt={opt} (C={C}, M_out={M_out})")
    print("  [ok] projection has minimum cardinality (matches brute oracle)")


def test_idempotent():
    rng = np.random.default_rng(22)
    for _ in range(1000):
        K = int(rng.integers(3, 13))
        C = random_C(rng, K)
        ncomp = len(components(C))
        P = project_to_budget(C, max(ncomp, 1))
        assert sorted(P) == sorted(C), "projection changed an already-in-budget set"
    print("  [ok] projection is a no-op when already within budget")


if __name__ == "__main__":
    print("Running projection tests ...")
    test_superset_and_budget()
    test_minimum_cardinality()
    test_idempotent()
    print("ALL TESTS PASSED")
