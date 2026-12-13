"""
Tests for calibration.py.

Coverage:
  1. MARGINAL COVERAGE (Theorem 3): on synthetic exchangeable data, mean
     empirical coverage over many trials lands in [1-alpha, 1-alpha+1/(n+1)]
     up to Monte-Carlo noise, for both min-CPS (M=1,anchor) and LMO-CPS (M=2).
  2. PIPELINE REDUCTION (Theorem 1): on strictly unimodal (no-tie) data, the
     M=1+anchor LMO-CPS calibrated output equals the min-CPS calibrated output
     (same q_hat, same per-sample sets).

Run:  python test_calibration.py
"""

from __future__ import annotations
import numpy as np

from calibration import split_conformal, score_vector
from entry_score import mincps_scores


def sample_dataset(rng, N, K, kind="generic"):
    if kind == "unimodal":
        P = np.empty((N, K))
        for i in range(N):
            mode = int(rng.integers(0, K))
            vals = np.empty(K)
            vals[mode] = 1.0
            cur = 1.0
            for j in range(mode - 1, -1, -1):
                cur *= rng.uniform(0.3, 0.85); vals[j] = cur
            cur = 1.0
            for j in range(mode + 1, K):
                cur *= rng.uniform(0.3, 0.85); vals[j] = cur
            P[i] = vals / vals.sum()
    else:
        P = rng.random((N, K)) + 0.05
        P = P / P.sum(1, keepdims=True)
    y = np.array([rng.choice(K, p=P[i]) for i in range(N)])
    return P, y


def test_marginal_coverage():
    rng = np.random.default_rng(30)
    alpha = 0.1
    N, K, n_cal = 400, 8, 200
    for name, M, anc in [("min-CPS", 1, True), ("LMO-CPS(M=2)", 2, False)]:
        covs = []
        for _ in range(150):
            P, y = sample_dataset(rng, N, K, kind="generic")
            idx = rng.permutation(N)
            cal, test = idx[:n_cal], idx[n_cal:]
            r = split_conformal(P, y, cal, test, M=M, anchor_on=anc, alpha=alpha)
            covs.append(r.coverage)
        mean_cov = float(np.mean(covs))
        # marginal guarantee: 1-alpha <= E[cov] <= 1-alpha + 1/(n_cal+1)
        lo = (1 - alpha) - 0.01
        hi = (1 - alpha) + 1.0 / (n_cal + 1) + 0.01
        assert lo <= mean_cov <= hi, \
            f"{name}: mean coverage {mean_cov:.4f} outside [{lo:.3f},{hi:.3f}]"
        print(f"  [ok] {name}: mean coverage {mean_cov:.4f} "
              f"(target >= {1-alpha:.2f})")


def test_pipeline_reduction():
    rng = np.random.default_rng(31)
    N, K, n_cal = 300, 9, 150
    for _ in range(40):
        P, y = sample_dataset(rng, N, K, kind="unimodal")
        idx = rng.permutation(N)
        cal, test = idx[:n_cal], idx[n_cal:]
        # LMO-CPS M=1 + anchor
        r_lmo = split_conformal(P, y, cal, test, M=1, anchor_on=True, alpha=0.1)
        # min-CPS via reference score plugged into the same pipeline
        r_mc = split_conformal(P, y, cal, test, M=1, alpha=0.1,
                               score_fn=lambda p: mincps_scores(p))
        assert abs(r_lmo.q_hat - r_mc.q_hat) < 1e-9, \
            f"q_hat differs: lmo={r_lmo.q_hat} mc={r_mc.q_hat}"
        assert abs(r_lmo.coverage - r_mc.coverage) < 1e-12
        assert abs(r_lmo.avg_size - r_mc.avg_size) < 1e-12
    print("  [ok] M=1+anchor pipeline == min-CPS pipeline (q_hat, coverage, size)")


if __name__ == "__main__":
    print("Running calibration tests ...")
    test_marginal_coverage()
    test_pipeline_reduction()
    print("ALL TESTS PASSED")
