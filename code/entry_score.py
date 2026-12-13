"""
Label-level entry scores for LMO-CPS (paper Section 4.4).

For each label y, the entry length and entry score are
    l_M(x, y) = min{ l : y in B*_M(x; l) }          (eq. 7)
    S_M(x, y) = P*_M(x; l_M(x, y))                  (eq. 8)
with S_M = +inf if y never enters. Smaller score = label is selected by the
optimal region already under a small mass budget (structurally more credible).
The regularized score S_{M,gamma} is identical via F*_{M,gamma}.

This is the score that split conformal calibration freezes and thresholds
(Section 4.5). The headline guarantee of the project is Theorem 1: with M=1 and
anchor=mode, S_1 equals the min-CPS cumulative-mass score exactly. That check
lives in test_entry_score.py.

Labels are 1-indexed.
"""

from __future__ import annotations

import numpy as np

from dp import DPResult, solve_dp


def entry_scores(res: DPResult) -> np.ndarray:
    """
    Entry score S_M(x, .) for every label, read off the DP frontier.

    The score of a label y is the mass budget that must be *exceeded* for y to
    enter the optimal region -- i.e. the entry threshold

        S_M(x, y) = inf{tau : y in R^tau_M(x)} = P*_M(x; l0(y) - 1),

    where l0(y) = min{l : y in B*(l)} is the first length budget whose optimal
    region contains y, and P*_M(x; 0) = 0 (the empty region).  Derivation:
    y in R^tau  <=>  l(tau) >= l0(y)  <=>  tau > P*(l0(y) - 1), where
    l(tau) = min{l : P*(l) >= tau}.

    SANITY: the global mode has l0 = 1, hence S(mode) = P*(0) = 0 -- the mode
    is in the set for EVERY positive threshold, as it must be.  (An earlier
    version returned P*(l0), giving the mode p_max and excluding it whenever
    qhat < p_max; that off-by-one is fixed here and matches route_a.py.)

    Returns
    -------
    S : array (K+1,), 1-indexed (S[0] is unused / +inf); +inf if y never enters.
    """
    K = len(res.P_star) - 1
    S = np.full(K + 1, np.inf, dtype=np.float64)
    seen = set()
    for l in range(0, K + 1):
        # Mass achievable with l-1 labels; the empty region (l-1 == 0) has mass
        # 0.  dp.py stores P_star[0] = -inf as a sentinel, so override it to 0.
        prev = res.P_star[l - 1] if l >= 2 else 0.0
        for y in res.regions[l]:
            if y not in seen:
                S[y] = prev
                seen.add(y)
    return S


def entry_scores_for(p: np.ndarray, M: int, gamma: float = 0.0,
                     anchor=None) -> np.ndarray:
    """Convenience: solve the DP and return entry scores in one call."""
    return entry_scores(solve_dp(p, M, gamma=gamma, anchor=anchor))


def mincps_scores(p: np.ndarray) -> np.ndarray:
    """
    Reference min-CPS cumulative-mass score, the object the Theorem-1 reduction
    must reproduce.  Expand greedily from the mode, always adding the strictly
    larger neighbour; the score of a label is the cumulative mass of the anchored
    interval *just before* that label is added -- i.e. the budget that must be
    exceeded for the anchored interval to reach it (the nested-family entry
    threshold).  Consequently the mode scores 0 (it is in the interval at every
    positive budget), matching entry_scores above.

    Returns array (K+1,), 1-indexed (index 0 unused).
    """
    p = np.asarray(p, dtype=np.float64)
    K = len(p)
    S = np.full(K + 1, np.inf, dtype=np.float64)
    mode = int(np.argmax(p))           # 0-indexed; ties -> leftmost
    lo = hi = mode
    S[mode + 1] = 0.0                  # mode is in for every tau > 0
    mass = float(p[mode])              # current interval mass (mode included)
    NEG = float("-inf")
    while hi - lo + 1 < K:
        left = p[lo - 1] if lo - 1 >= 0 else NEG
        right = p[hi + 1] if hi + 1 < K else NEG
        if right > left + 1e-12:
            hi += 1
            S[hi + 1] = mass; mass += float(p[hi])
        elif left > right + 1e-12:
            lo -= 1
            S[lo + 1] = mass; mass += float(p[lo])
        else:
            # tie / one side exhausted: prefer right if available, else left
            if hi + 1 < K:
                hi += 1
                S[hi + 1] = mass; mass += float(p[hi])
            elif lo - 1 >= 0:
                lo -= 1
                S[lo + 1] = mass; mass += float(p[lo])
            else:
                break
    return S


if __name__ == "__main__":
    p = np.array([0.05, 0.30, 0.02, 0.28, 0.05, 0.30])
    S2 = entry_scores_for(p, M=2)
    print("M=2 entry scores (1-indexed):")
    for y in range(1, len(p) + 1):
        print(f"  y={y}: S={S2[y]:.3f}")
