"""
Tests for entry_score.py.

Coverage:
  1. REDUCTION (Theorem 1, the project's most important integration test):
     with M=1 and anchor=mode on strictly radial-monotone unimodal p (no-tie
     regime), entry_scores == min-CPS cumulative-mass score for every label.
  2. Entry scores match a brute-force entry-score oracle for random distinct p,
     M in {1,2,3}, with/without anchoring and with gamma>=0 (no mass-tie regime,
     almost surely under continuous random p).
  3. Sanity: all scores finite; the lowest score belongs to the global mode;
     for gamma=0 scores lie in [0,1]; the calibrated set {y:S<=q} is monotone
     in q.

Run:  python test_entry_score.py
"""

from __future__ import annotations
import numpy as np

from dp import solve_dp
from entry_score import entry_scores, entry_scores_for, mincps_scores
from brute_force import brute_frontier


def random_distinct_p(rng, K):
    """Continuous random p with (almost surely) all-distinct subset masses."""
    x = rng.random(K) + 0.05
    return x / x.sum()


def strict_unimodal_p(rng, K):
    mode = int(rng.integers(0, K))
    vals = np.empty(K, dtype=np.float64)
    vals[mode] = 1.0
    cur = 1.0
    for i in range(mode - 1, -1, -1):
        cur *= rng.uniform(0.30, 0.85)
        vals[i] = cur
    cur = 1.0
    for i in range(mode + 1, K):
        cur *= rng.uniform(0.30, 0.85)
        vals[i] = cur
    if len(np.unique(vals)) != K:
        return strict_unimodal_p(rng, K)
    return vals / vals.sum()


def brute_entry_scores(p, M, gamma=0.0, anchor=None):
    # Entry threshold: score = frontier mass just BEFORE the label enters, i.e.
    # bP[l0 - 1] with bP[-1] := 0 (matches entry_score.entry_scores; the mode,
    # entering at l0 = 1, scores bP[0's predecessor] = 0).
    bP, bReg = brute_frontier(p, M, gamma=gamma, anchor=anchor)
    K = len(p)
    S = np.full(K + 1, np.inf)
    seen = set()
    for l in range(K + 1):
        if bReg[l] is None:
            continue
        prev = bP[l - 1] if (l >= 2 and bP[l - 1] > -np.inf) else 0.0
        for y in bReg[l]:
            if y not in seen:
                S[y] = prev
                seen.add(y)
    return S


def test_reduction_score_to_mincps():
    rng = np.random.default_rng(10)
    n = 0
    for _ in range(1200):
        K = int(rng.integers(4, 13))
        p = strict_unimodal_p(rng, K)
        mode = int(np.argmax(p)) + 1
        S_dp = entry_scores_for(p, M=1, anchor=mode)
        S_mc = mincps_scores(p)
        assert np.allclose(S_dp[1:], S_mc[1:], atol=1e-9), (
            f"score reduction FAILED\n dp={np.round(S_dp[1:],4)}\n "
            f"mc={np.round(S_mc[1:],4)}\n p={np.round(p,4)}")
        n += 1
    print(f"  [ok] M=1+anchor entry score == min-CPS score ({n} instances)")


def test_entry_scores_match_brute():
    rng = np.random.default_rng(11)
    n = 0
    for _ in range(1200):
        K = int(rng.integers(3, 12))
        p = random_distinct_p(rng, K)
        M = int(rng.integers(1, 4))
        gamma = float(rng.choice([0.0, 0.03]))
        anchor = int(rng.integers(1, K + 1)) if rng.random() < 0.4 else None
        S_dp = entry_scores_for(p, M, gamma=gamma, anchor=anchor)
        S_bf = brute_entry_scores(p, M, gamma=gamma, anchor=anchor)
        # finite where brute is finite; equal there
        fin = np.isfinite(S_bf)
        assert np.allclose(S_dp[fin], S_bf[fin], atol=1e-9), (
            f"entry-score mismatch (K={K},M={M},gamma={gamma},anchor={anchor})\n"
            f" dp={np.round(S_dp,4)}\n bf={np.round(S_bf,4)}\n p={np.round(p,4)}")
        n += 1
    print(f"  [ok] entry scores match brute oracle ({n} instances)")


def test_sanity():
    rng = np.random.default_rng(12)
    for _ in range(300):
        K = int(rng.integers(3, 14))
        p = random_distinct_p(rng, K)
        M = int(rng.integers(1, 4))
        S = entry_scores_for(p, M, gamma=0.0)[1:]
        assert np.isfinite(S).all(), "some label never entered (should be finite)"
        assert (S >= -1e-9).all() and (S <= 1.0 + 1e-9).all(), "score out of [0,1]"
        # lowest score is the global mode (no anchor)
        assert int(np.argmin(S)) == int(np.argmax(p)), "min-score label != mode"
        # nested calibrated sets: {y:S<=q} grows with q
        qs = np.sort(np.unique(S))
        prev = -1
        for q in qs:
            sz = int((S <= q + 1e-12).sum())
            assert sz >= prev, "calibrated set not monotone in q"
            prev = sz
    print("  [ok] scores finite, in [0,1], min at mode, sets monotone in q")


if __name__ == "__main__":
    print("Running entry_score tests ...")
    test_reduction_score_to_mincps()
    test_entry_scores_match_brute()
    test_sanity()
    print("ALL TESTS PASSED")
