"""
Brute-force oracle for the LMO-CPS base-region DP (paper Section 4.1/4.3).

Enumerates every subset B of [K], keeps those that are unions of at most M
maximal runs (= at most M non-adjacent intervals, i.e. B in U_M), and computes
the optimal-value frontier directly. For K <= ~14 this is exhaustive ground
truth for testing dp.solve_dp.

Used by test_dp.py. Labels are 1-indexed in returned regions.
"""

from __future__ import annotations

from itertools import combinations
from typing import List, Optional, Tuple

import numpy as np

NEG = float("-inf")


def count_runs(sorted_idx: List[int]) -> int:
    """Number of maximal runs of consecutive integers in a sorted index list."""
    if not sorted_idx:
        return 0
    runs = 1
    for a, b in zip(sorted_idx, sorted_idx[1:]):
        if b != a + 1:
            runs += 1
    return runs


def brute_frontier(p: np.ndarray, M: int, gamma: float = 0.0,
                   anchor: Optional[int] = None
                   ) -> Tuple[np.ndarray, List[Optional[List[int]]]]:
    """
    Exhaustive frontier.

    Returns
    -------
    P_star : array (K+1,), P_star[l] = max value (mass - gamma|B|) over B in U_M
             with |B| <= l (and anchor in B if given); -inf if infeasible.
    regions: list (K+1) of a region (1-indexed labels) achieving each P_star[l],
             or None if infeasible at that budget.
    """
    p = np.asarray(p, dtype=np.float64)
    K = len(p)
    anchor0 = (anchor - 1) if anchor is not None else None   # 0-indexed

    # Best exact value per exact length.
    best_val = np.full(K + 1, NEG, dtype=np.float64)
    best_reg: List[Optional[List[int]]] = [None] * (K + 1)

    for l in range(0, K + 1):
        for combo in combinations(range(K), l):
            idx = list(combo)
            if count_runs(idx) > M:
                continue
            if anchor0 is not None and anchor0 not in idx:
                continue
            mass = float(p[idx].sum()) if idx else 0.0
            val = mass - gamma * l
            if val > best_val[l] + 1e-12:
                best_val[l] = val
                best_reg[l] = [i + 1 for i in idx]   # 1-indexed

    # P_star[l] = max over l' <= l (monotone cumulative), region = fewest-label.
    P_star = np.full(K + 1, NEG, dtype=np.float64)
    regions: List[Optional[List[int]]] = [None] * (K + 1)
    cur_v = NEG
    cur_r: Optional[List[int]] = None
    for l in range(0, K + 1):
        if best_val[l] > cur_v + 1e-12:
            cur_v = best_val[l]
            cur_r = best_reg[l]
        P_star[l] = cur_v
        regions[l] = list(cur_r) if cur_r is not None else None
    return P_star, regions


def mincps_interval(p: np.ndarray, tau: float) -> Tuple[List[int], float]:
    """
    Reference min-CPS region: the shortest contiguous interval CONTAINING THE
    MODE with mass >= tau, found by greedy expansion from the mode (paper
    Section 3). Returns (sorted 1-indexed labels, mass).

    On ties (both neighbours equal) expands to the higher-probability side, then
    leftmost; this matches a deterministic anchored expansion.
    """
    p = np.asarray(p, dtype=np.float64)
    K = len(p)
    mode = int(np.argmax(p))            # 0-indexed; ties -> leftmost (argmax)
    lo = hi = mode
    mass = p[mode]
    while mass < tau - 1e-12:
        left_val = p[lo - 1] if lo - 1 >= 0 else NEG
        right_val = p[hi + 1] if hi + 1 < K else NEG
        if right_val > left_val + 1e-12:
            hi += 1
            mass += p[hi]
        elif left_val > right_val + 1e-12:
            lo -= 1
            mass += p[lo]
        else:
            # tie (or both exhausted on one side): prefer extending right if
            # available, else left.
            if hi + 1 < K:
                hi += 1
                mass += p[hi]
            elif lo - 1 >= 0:
                lo -= 1
                mass += p[lo]
            else:
                break
    return list(range(lo + 1, hi + 2)), float(mass)   # 1-indexed inclusive
