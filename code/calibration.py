"""
Split conformal calibration for LMO-CPS (paper Section 4.5, Theorem 3).

Given a FROZEN score (M, gamma, anchor policy, tie-break) and a calibration set,
compute q_hat = the ceil((1-alpha)(n+1))-th smallest calibration score, and
output C(x) = {y : S_M(x,y) <= q_hat}, optionally projected to an output budget
M' (Section 4.6). Coverage P{Y in C(X)} >= 1-alpha holds for any frozen score.

This module deliberately does NOT select hyperparameters; per the four-way split
protocol (Table 1), M/gamma/M'/tie-break are chosen on D_tune and frozen before
D_cal is touched. Here we only consume frozen settings and produce q_hat + sets.

Conventions:
  * probs : array (N, K), rows are per-sample probability vectors.
  * labels: array (N,), 0-indexed TRUE class column into probs (so the 1-indexed
            label used internally is labels[i] + 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from dp import solve_dp
from entry_score import entry_scores
from projection import components, project_to_budget

EPS = 1e-12


def score_vector(p: np.ndarray, M: int, gamma: float = 0.0,
                 anchor_on: bool = False) -> np.ndarray:
    """Entry scores S_M(x, .) for one sample. anchor_on -> anchor at the mode."""
    anchor = int(np.argmax(p)) + 1 if anchor_on else None
    res = solve_dp(p, M, gamma=gamma, anchor=anchor)
    return entry_scores(res)            # 1-indexed, length K+1


def conformal_quantile(cal_scores: Sequence[float], alpha: float) -> float:
    """ceil((1-alpha)(n+1))-th smallest score; +inf if the index exceeds n."""
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = len(s)
    k = int(np.ceil((1.0 - alpha) * (n + 1)))
    if k > n:
        return float("inf")
    return float(s[k - 1])


@dataclass
class CalibrationResult:
    q_hat: float
    coverage: float
    avg_size: float
    avg_components: float
    top1_excl_rate: float          # fraction of test sets excluding the mode
    n_cal: int
    n_test: int
    M: int
    gamma: float
    anchor_on: bool
    M_out: Optional[int]


def split_conformal(probs: np.ndarray, labels: np.ndarray,
                    cal_idx: Sequence[int], test_idx: Sequence[int],
                    M: int, gamma: float = 0.0, anchor_on: bool = False,
                    alpha: float = 0.1, M_out: Optional[int] = None,
                    score_fn=None) -> CalibrationResult:
    """
    Run split conformal with a frozen score and report stratifiable metrics.

    score_fn(p) -> 1-indexed score array may be supplied to override the LMO-CPS
    DP score (used to plug in the min-CPS reference score for the reduction test).
    """
    probs = np.asarray(probs, dtype=np.float64)
    K = probs.shape[1]

    def scores_of(i):
        if score_fn is not None:
            return score_fn(probs[i])
        return score_vector(probs[i], M, gamma=gamma, anchor_on=anchor_on)

    # Calibration scores at the true labels.
    cal_scores = []
    for i in cal_idx:
        y1 = int(labels[i]) + 1
        cal_scores.append(scores_of(i)[y1])
    q_hat = conformal_quantile(cal_scores, alpha)

    # Test sets.
    covered = 0
    total_size = 0
    total_comp = 0
    top1_excl = 0
    for i in test_idx:
        S = scores_of(i)
        set1 = [y for y in range(1, K + 1) if S[y] <= q_hat + EPS]
        if M_out is not None and len(components(set1)) > M_out:
            set1 = project_to_budget(set1, M_out)
        y1 = int(labels[i]) + 1
        if y1 in set1:
            covered += 1
        total_size += len(set1)
        total_comp += len(components(set1))
        mode1 = int(np.argmax(probs[i])) + 1
        if mode1 not in set1:
            top1_excl += 1

    n_test = len(test_idx)
    return CalibrationResult(
        q_hat=q_hat,
        coverage=covered / n_test,
        avg_size=total_size / n_test,
        avg_components=total_comp / n_test,
        top1_excl_rate=top1_excl / n_test,
        n_cal=len(cal_idx), n_test=n_test,
        M=M, gamma=gamma, anchor_on=anchor_on, M_out=M_out,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, K = 800, 10
    P = rng.random((N, K)) + 0.05
    P = P / P.sum(1, keepdims=True)
    y = np.array([rng.choice(K, p=P[i]) for i in range(N)])   # exchangeable
    idx = rng.permutation(N)
    cal, test = idx[:400], idx[400:]
    for name, M, anc in [("min-CPS (M=1,anc)", 1, True),
                         ("LMO-CPS (M=2)", 2, False)]:
        r = split_conformal(P, y, cal, test, M=M, anchor_on=anc, alpha=0.1)
        print(f"{name:20s}: cov={r.coverage:.3f} size={r.avg_size:.2f} "
              f"comp={r.avg_components:.2f} q_hat={r.q_hat:.3f}")
