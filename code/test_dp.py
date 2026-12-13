"""
Tests for dp.py against the brute-force oracle (brute_force.py).

Coverage:
  1. P_star frontier matches brute force for random p, M in {1,2,3}, gamma in
     {0, 0.05}, with and without anchoring (K <= 12).
  2. Recovered regions are valid: <= M runs, length <= budget, contain the
     anchor when anchoring, and their realised value matches P_star.
  3. M=1 frontier regions are single contiguous intervals.
  4. Monotonicity: P_star non-decreasing in l (gamma=0).
  5. Reduction sanity (Theorem 1, no-tie regime): for strictly radial-monotone
     unimodal p, M=1 + anchor=mode reproduces the min-CPS greedy interval at
     every tau breakpoint.

Run:  python test_dp.py
"""

from __future__ import annotations
import numpy as np

from dp import solve_dp, region_at_budget
from brute_force import brute_frontier, mincps_interval, count_runs


def random_p(rng, K):
    style = rng.integers(0, 3)
    if style == 0:
        x = rng.random(K)
    elif style == 1:
        grid = np.arange(K)
        c1, c2 = rng.integers(0, K, size=2)
        x = (np.exp(-0.5 * ((grid - c1) / 1.3) ** 2)
             + rng.random() * np.exp(-0.5 * ((grid - c2) / 1.3) ** 2)
             + 0.02 * rng.random(K))
    else:
        x = rng.random(K) ** 5
    return x / x.sum()


def strict_unimodal_p(rng, K):
    """
    Strictly radial-monotone unimodal p with ALL-DISTINCT values (Assumption 1
    in its no-tie form). Each side decreases by independent random factors, so
    the two sides are asymmetric and no two labels (incl. equidistant ones)
    share a value -> the shortest anchored interval is unique at every tau and
    min-CPS expansion is unambiguous.
    """
    mode = int(rng.integers(0, K))
    vals = np.empty(K, dtype=np.float64)
    vals[mode] = 1.0
    cur = 1.0
    for i in range(mode - 1, -1, -1):           # leftwards, strictly decreasing
        cur *= rng.uniform(0.30, 0.85)
        vals[i] = cur
    cur = 1.0
    for i in range(mode + 1, K):                # rightwards, strictly decreasing
        cur *= rng.uniform(0.30, 0.85)
        vals[i] = cur
    # distinctness across the two sides is almost sure; guard anyway
    if len(np.unique(vals)) != K:
        return strict_unimodal_p(rng, K)
    return vals / vals.sum()


def test_frontier_matches_brute():
    rng = np.random.default_rng(0)
    n_checked = 0
    for _ in range(1500):
        K = int(rng.integers(3, 13))
        p = random_p(rng, K)
        M = int(rng.integers(1, 4))
        gamma = float(rng.choice([0.0, 0.05]))
        anchor = None
        if rng.random() < 0.5:
            anchor = int(rng.integers(1, K + 1))
        res = solve_dp(p, M, gamma=gamma, anchor=anchor)
        bP, bReg = brute_frontier(p, M, gamma=gamma, anchor=anchor)
        for l in range(K + 1):
            dv = res.P_star[l]
            bv = bP[l]
            if bv == float("-inf"):
                assert dv == float("-inf"), \
                    f"DP feasible where brute infeasible (l={l}, anchor={anchor})"
            else:
                assert abs(dv - bv) < 1e-9, \
                    f"value mismatch l={l}: dp={dv} brute={bv} (K={K},M={M}," \
                    f"gamma={gamma},anchor={anchor})\n p={p}"
        n_checked += 1
    print(f"  [ok] frontier matches brute force ({n_checked} random instances)")


def test_regions_valid():
    rng = np.random.default_rng(1)
    for _ in range(1000):
        K = int(rng.integers(3, 13))
        p = random_p(rng, K)
        M = int(rng.integers(1, 4))
        gamma = float(rng.choice([0.0, 0.05]))
        anchor = int(rng.integers(1, K + 1)) if rng.random() < 0.5 else None
        res = solve_dp(p, M, gamma=gamma, anchor=anchor)
        for l in range(K + 1):
            reg = res.regions[l]
            if res.P_star[l] == float("-inf"):
                continue
            idx0 = sorted(y - 1 for y in reg)
            assert count_runs(idx0) <= M, f"too many runs at l={l}: {reg}"
            assert len(reg) <= l, f"region longer than budget at l={l}: {reg}"
            if anchor is not None and reg:
                assert anchor in reg, f"anchor {anchor} missing at l={l}: {reg}"
            # realised value equals P_star
            val = float(p[idx0].sum()) - gamma * len(reg) if reg else 0.0
            assert abs(val - res.P_star[l]) < 1e-9, \
                f"region value {val} != P_star {res.P_star[l]} at l={l}"
    print("  [ok] recovered regions valid (runs<=M, len<=budget, anchor, value)")


def test_M1_is_contiguous():
    rng = np.random.default_rng(2)
    for _ in range(500):
        K = int(rng.integers(3, 13))
        p = random_p(rng, K)
        res = solve_dp(p, M=1)
        for l in range(K + 1):
            reg = res.regions[l]
            if reg:
                idx0 = sorted(y - 1 for y in reg)
                assert count_runs(idx0) == 1, f"M=1 not contiguous: {reg}"
    print("  [ok] M=1 regions are single contiguous intervals")


def test_monotone():
    rng = np.random.default_rng(3)
    for _ in range(500):
        K = int(rng.integers(3, 13))
        p = random_p(rng, K)
        M = int(rng.integers(1, 4))
        res = solve_dp(p, M, gamma=0.0)
        d = np.diff(res.P_star)
        assert (d >= -1e-12).all(), "P_star not monotone non-decreasing"
        assert res.mass[-1] >= 1.0 - 1e-9, "full-budget mass should be ~1"
    print("  [ok] P_star monotone; full-budget mass = 1")


def test_reduction_to_mincps():
    """Theorem 1 (no-tie regime): M=1 anchored == min-CPS greedy interval."""
    rng = np.random.default_rng(4)
    n_checks = 0
    for _ in range(800):
        K = int(rng.integers(4, 13))
        p = strict_unimodal_p(rng, K)
        mode = int(np.argmax(p)) + 1   # 1-indexed
        res = solve_dp(p, M=1, anchor=mode)
        for tau in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
            dp_reg = region_at_budget(res, tau)
            mc_reg, _ = mincps_interval(p, tau)
            assert dp_reg == mc_reg, (
                f"reduction FAILED tau={tau}: dp={dp_reg} mincps={mc_reg}\n"
                f"p={np.round(p,4)} mode={mode}")
            n_checks += 1
    print(f"  [ok] M=1+anchor reduces to min-CPS ({n_checks} tau-checks, no-tie regime)")


if __name__ == "__main__":
    print("Running dp tests ...")
    test_frontier_matches_brute()
    test_regions_valid()
    test_M1_is_contiguous()
    test_monotone()
    test_reduction_to_mincps()
    print("ALL TESTS PASSED")
