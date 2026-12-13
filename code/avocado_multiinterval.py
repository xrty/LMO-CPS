from __future__ import annotations
import os as _os; _DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "data")

import os
from itertools import combinations
from typing import List, Optional, Tuple

import numpy as np

from multimodality import diagnose, classify_stratum, StrataThresholds

AVOCADO_SCORES = _os.path.join(_DATA, "avocado", "files", "score.npy")
AVOCADO_LABELS = _os.path.join(_DATA, "avocado", "files", "label.npy")

TAU_GRID = [0.80, 0.90, 0.95]
EPS = 1e-12

M2_SUBSET_CAP = 300
M2_SEED = 0

def count_intervals(selected_0idx: List[int]) -> int:
    if not selected_0idx:
        return 0
    s = sorted(selected_0idx)
    runs = 1
    for a, b in zip(s, s[1:]):
        if b != a + 1:
            runs += 1
    return runs

def highest_density_set(p: np.ndarray, tau: float) -> Tuple[List[int], int, int, float]:
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="stable")
    csum = 0.0
    chosen: List[int] = []
    for pos in order:
        chosen.append(int(pos))
        csum += p[pos]
        if csum >= tau - EPS:
            break
    length = len(chosen)
    n_int = count_intervals(chosen)
    labels_1idx = sorted(c + 1 for c in chosen)
    return labels_1idx, length, n_int, csum

def best_single_interval(p: np.ndarray, tau: float
                         ) -> Tuple[Optional[Tuple[int, int]], int, float]:
    p = np.asarray(p, dtype=np.float64)
    K = len(p)
    best_len = K + 1
    best_iv: Optional[Tuple[int, int]] = None
    best_mass = 0.0
    for i in range(K):
        s = 0.0
        for j in range(i, K):
            s += p[j]
            if s >= tau - EPS:
                L = j - i + 1
                if L < best_len:
                    best_len = L
                    best_iv = (i + 1, j + 1)
                    best_mass = s
                break
    if best_iv is None:
        best_len = K
    return best_iv, best_len, best_mass

def best_two_interval_brute(p: np.ndarray, tau: float
                            ) -> Tuple[int, object]:
    p = np.asarray(p, dtype=np.float64)
    K = len(p)
    C = np.concatenate([[0.0], np.cumsum(p)])

    _, best, _ = best_single_interval(p, tau)
    best_cfg: object = "single"

    for i1 in range(K):
        for j1 in range(i1, K):
            l1 = j1 - i1 + 1
            if l1 >= best:
                break
            m1 = C[j1 + 1] - C[i1]
            for i2 in range(j1 + 2, K):
                for j2 in range(i2, K):
                    if l1 + (j2 - i2 + 1) >= best:
                        break
                    if m1 + (C[j2 + 1] - C[i2]) >= tau - EPS:
                        best = l1 + (j2 - i2 + 1)
                        best_cfg = ((i1 + 1, j1 + 1), (i2 + 1, j2 + 1))
                        break
    return best, best_cfg

def brute_min_subset_cardinality(p: np.ndarray, tau: float) -> int:
    p = np.asarray(p, dtype=np.float64)
    K = len(p)
    for l in range(1, K + 1):
        for combo in combinations(range(K), l):
            if p[list(combo)].sum() >= tau - EPS:
                return l
    return K

def hd_batch(probs: np.ndarray, tau: float):
    N, K = probs.shape
    order = np.argsort(-probs, axis=1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=1)
    csum = np.cumsum(sorted_p, axis=1)
    reach = csum >= (tau - EPS)
    any_reach = reach.any(axis=1)
    length = np.where(any_reach, reach.argmax(axis=1) + 1, K)
    mass = csum[np.arange(N), length - 1]

    rank = np.empty((N, K), dtype=np.int64)
    rows = np.arange(N)[:, None]
    rank[rows, order] = np.arange(K)[None, :]
    mask = rank < length[:, None]

    prev = np.concatenate([np.zeros((N, 1), dtype=bool), mask[:, :-1]], axis=1)
    starts = mask & ~prev
    n_int = starts.sum(axis=1)
    return length, n_int, mass

def single_batch(probs: np.ndarray, tau: float) -> np.ndarray:
    N, K = probs.shape
    C = np.concatenate([np.zeros((N, 1)), np.cumsum(probs, axis=1)], axis=1)
    best = np.full(N, K, dtype=np.int64)
    found = np.zeros(N, dtype=bool)
    for L in range(1, K + 1):
        wins = C[:, L:] - C[:, :K + 1 - L]
        has = (wins >= tau - EPS).any(axis=1)
        newly = has & ~found
        best[newly] = L
        found |= has
        if found.all():
            break
    return best

def load_avocado():
    probs = np.load(AVOCADO_SCORES).astype(np.float64)
    labels = np.load(AVOCADO_LABELS)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs, labels

def compute_strata(probs: np.ndarray) -> np.ndarray:
    N, K = probs.shape
    prom = max(0.005, min(0.03, 2.0 / K))
    thr = StrataThresholds()
    strata = np.empty(N, dtype=object)
    for i in range(N):
        r = diagnose(probs[i], prominence=prom)
        strata[i] = classify_stratum(r, thr)
    return strata

def audit():
    print("=" * 74)
    print("AVOCADO MULTI-INTERVAL VALIDATION  (brute force, no DP)")
    print("=" * 74)

    probs, labels = load_avocado()
    N, K = probs.shape
    print(f"  scores: {AVOCADO_SCORES}")
    print(f"  shape = ({N}, {K}), row-sum mean = {probs.sum(1).mean():.6f}")
    print(f"  label range = [{int(labels.min())}, {int(labels.max())}]")

    print("\n  Computing multimodality strata (prominence ~ 2/K) ...")
    strata = compute_strata(probs)
    uni = strata == "unimodal"
    weak = strata == "weak_mm"
    strong = strata == "strong_mm"
    print(f"    unimodal={uni.mean():.2%}  weak_mm={weak.mean():.2%}  "
          f"strong_mm={strong.mean():.2%}")

    rng = np.random.default_rng(M2_SEED)

    for tau in TAU_GRID:
        print("\n" + "#" * 74)
        print(f"### tau = {tau:.2f}")
        print("#" * 74)

        L1 = single_batch(probs, tau).astype(np.int64)
        Linf, n_int, mass = hd_batch(probs, tau)
        Linf = Linf.astype(np.int64)
        saving = L1 - Linf
        multi = n_int >= 2

        print(f"\n  mean L1 (single interval)   = {L1.mean():.3f}")
        print(f"  mean Linf (density line)    = {Linf.mean():.3f}")
        print(f"  mean saving (L1 - Linf)     = {saving.mean():.3f} labels")
        print(f"  fraction multi-interval     = {multi.mean():.2%}   "
              f"<-- (n_int >= 2): the core 'does Avocado need us' signal")

        print(f"\n  n_int histogram (M=inf optimum):")
        for n in range(1, 7):
            c = int((n_int == n).sum())
            if c:
                print(f"    n_int = {n}: {c:>6d} ({c / N:>6.2%})")
        c_hi = int((n_int >= 7).sum())
        if c_hi:
            print(f"    n_int >= 7: {c_hi:>6d} ({c_hi / N:>6.2%})")

        if multi.any():
            sv = saving[multi]
            print(f"\n  Among the {int(multi.sum())} multi-interval samples:")
            print(f"    mean saving        = {sv.mean():.3f} labels")
            print(f"    saving >= 1 label  = {(sv >= 1).mean():.2%}")
            print(f"    saving >= 2 labels = {(sv >= 2).mean():.2%}")
            n2 = int(((n_int == 2) & multi).sum())
            print(f"    n_int == 2 (so M=2 already optimal): "
                  f"{n2}/{int(multi.sum())} = {n2 / multi.sum():.2%}")
        else:
            print("\n  No multi-interval samples at this tau.")

        print(f"\n  By multimodality stratum:")
        print(f"    {'stratum':<10} {'n':>6} {'frac_multi':>11} {'mean_saving':>12}")
        for name, m in [("unimodal", uni), ("weak_mm", weak), ("strong_mm", strong)]:
            n_s = int(m.sum())
            if n_s == 0:
                print(f"    {name:<10} {0:>6}        --           --")
                continue
            fm = multi[m].mean()
            ms = saving[m].mean()
            print(f"    {name:<10} {n_s:>6} {fm:>10.2%} {ms:>12.3f}")

        if abs(tau - 0.90) < 1e-9 and multi.any():
            print(f"\n  --- examples (largest saving, tau={tau}) ---")
            idxs = np.argsort(-saving)[:3]
            for i in idxs:
                labs, l_inf, ni, m = highest_density_set(probs[i], tau)
                iv, l1, m1 = best_single_interval(probs[i], tau)
                print(f"    idx={int(i):5d}: L1={l1} (interval {iv}, mass {m1:.3f})"
                      f"  vs  Linf={l_inf} in {ni} intervals (mass {m:.3f})")
                print(f"      density-line labels (1-idx): {labs}")
                top = np.argsort(-probs[i])[:8]
                top_str = ", ".join(f"y={int(t)+1}:{probs[i, t]:.3f}"
                                    for t in sorted(top))
                print(f"      top-8 p: {top_str}")

        hard = np.where(n_int >= 3)[0]
        if len(hard):
            sub = hard if len(hard) <= M2_SUBSET_CAP else rng.choice(
                hard, size=M2_SUBSET_CAP, replace=False)
            residuals = []
            exact = 0
            for i in sub:
                l2, _ = best_two_interval_brute(probs[i], tau)
                residuals.append(l2 - int(Linf[i]))
                if l2 == int(Linf[i]):
                    exact += 1
            residuals = np.array(residuals)
            print(f"\n  M=2 budget on the n_int>=3 subset "
                  f"({len(sub)} of {len(hard)} sampled):")
            print(f"    mean residual (L2 - Linf) = {residuals.mean():.3f} labels")
            print(f"    L2 == Linf (M=2 already optimal) = "
                  f"{exact}/{len(sub)} = {exact / len(sub):.2%}")

    print("\n" + "=" * 74)
    print("READING GUIDE")
    print("=" * 74)
    print("  fraction multi-interval > 0 and growing with tau  -> Avocado does")
    print("     exercise the LMO-CPS regime; the density line splits into")
    print("     disjoint pieces that beat the shortest single interval.")
    print("  If n_int is dominated by n_int == 2, a budget of M=2 captures the")
    print("     FULL unconstrained (M=inf) length benefit (since L2 == Linf there).")
    print("  Watch WHICH stratum carries the saving: if it sits in weak_mm /")
    print("     adjacent-bin 'comb-tooth' samples rather than strong_mm, the")
    print("     multi-interval win is a discretisation artifact, not a real")
    print("     bimodal signal (consistent with the Gate 0 finding).")

if __name__ == "__main__":
    audit()
