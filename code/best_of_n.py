from __future__ import annotations
import os as _os; _DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "data")

import argparse
import time
from collections import Counter

import numpy as np

from region_experiment import (
    get_qhat_ordinal_aps, sliding_window_predict_set, coverage_sliding,
    build_frontier, frontier_region_at, calibrate_tau_region,
)
from avocado_multiinterval import compute_strata

ALPHA = 0.10
N_TRIALS = 10
SEL_MARGIN = 0.01
EPS = 1e-12
GRID = 20001
STRATA = ["unimodal", "weak_mm", "strong_mm"]

def calibrate_tau_region_scan(frontiers, labels, cal, alpha, n_grid=GRID):
    idx = np.asarray(cal)
    n = len(idx)
    target = np.ceil((n + 1) * (1 - alpha)) / n
    Kp1 = len(frontiers[idx[0]][0])

    masses_mat = np.empty((n, Kp1))
    cov_mat = np.zeros((n, Kp1), dtype=bool)
    for r, i in enumerate(idx):
        masses, region_sets, _ = frontiers[i]
        masses_mat[r] = masses
        yi = int(labels[i]) + 1
        for l in range(Kp1):
            if yi in region_sets[l]:
                cov_mat[r, l] = True

    grid = np.linspace(0.0, 1.0, n_grid)[1:]
    covsum = np.zeros(grid.shape[0])
    for r in range(n):
        l = np.searchsorted(masses_mat[r], grid - EPS, side="left")
        np.clip(l, 0, Kp1 - 1, out=l)
        covsum += cov_mat[r, l]
    coverage = covsum / n
    feas = np.where(coverage >= target)[0]
    return float(grid[feas[0]]) if feas.size else 1.0
OCP = _DATA
AAAI = _DATA

PERM_DS = {
    "avocado":     (f"{OCP}/avocado/files/score.npy",           f"{OCP}/avocado/files/label.npy",  f"{OCP}/avocado/files"),
    "utkface":     (f"{OCP}/Pytorch-Age-Classifier/files/scores.npy", f"{OCP}/Pytorch-Age-Classifier/files/labels.npy", f"{OCP}/Pytorch-Age-Classifier/files"),
    "imdb":        (f"{OCP}/IMDB/OCP/files/scores.npy",         f"{OCP}/IMDB/OCP/files/labels.npy", f"{OCP}/IMDB/OCP/files"),
    "temperature": (f"{OCP}/temperature/files/score.npy",       f"{OCP}/temperature/files/label.npy", f"{OCP}/temperature/files"),
}
RNG_DS = {
    "dew":            (f"{AAAI}/date_estimation/full/scores.npy", f"{AAAI}/date_estimation/full/labels.npy"),
    "flightpriceall": (f"{OCP}/filghtPriceAll/files/score.npy",   f"{OCP}/filghtPriceAll/files/label.npy"),
}

def load_any(name):
    if name in PERM_DS:
        sp, lp, _ = PERM_DS[name]
    else:
        sp, lp = RNG_DS[name]
    p = np.load(sp).astype(np.float64)
    y = np.asarray(np.load(lp)).ravel()
    if p.ndim != 2:
        p = p.reshape(-1, p.shape[-1])
    if not np.allclose(p.sum(1), 1.0, atol=1e-2):
        e = np.exp(p - p.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
    return p.astype(np.float64), y.astype(int)

def three_folds(name, trial, n_work):
    if name in PERM_DS:
        perm = np.load(f"{PERM_DS[name][2]}/perm_trial{trial}.npy")
    else:
        perm = np.random.default_rng(trial).permutation(n_work)
    a, b = n_work // 3, 2 * (n_work // 3)
    return perm[:a], perm[a:b], perm[b:]

def region_sizes_cov(frs, labels, idx, tau, K):
    sizes = np.empty(len(idx)); cov = np.empty(len(idx))
    for t, i in enumerate(idx):
        masses, _, region_lists = frs[i]
        region, _ = frontier_region_at(masses, region_lists, tau)
        mask = np.zeros(K, bool); mask[np.asarray(region) - 1] = True
        sizes[t] = mask.sum(); cov[t] = mask[labels[i]]
    return sizes, cov

def strat_mean(sizes, cov, strata_idx, s):
    m = np.ones(len(sizes), bool) if s == "overall" else (strata_idx == s)
    if not m.any():
        return np.nan, np.nan
    return float(sizes[m].mean()), float(cov[m].mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(PERM_DS) + list(RNG_DS))
    ap.add_argument("N", nargs="?", type=int, default=4, help="max segment budget M (candidates 1..N)")
    args = ap.parse_args()
    name, MAXM = args.dataset, args.N
    cand = list(range(1, MAXM + 1))

    print("=" * 96)
    print(f"BEST-OF-N over M [{name}]  candidates M in {cand}   alpha={ALPHA}  ({N_TRIALS} trials, sel/cal/test)")
    print("=" * 96, flush=True)

    p, y = load_any(name)
    N_full, K = p.shape
    if name in PERM_DS:
        n_work = len(np.load(f"{PERM_DS[name][2]}/perm_trial0.npy"))
    else:
        n_work = N_full
    pw, yw = p[:n_work], y[:n_work]
    print(f"  N_full={N_full} K={K}  working set={n_work}"
          f"{'  (paper subsample)' if n_work < N_full else ''}", flush=True)

    print("  strata ...", flush=True)
    strata = compute_strata(pw)
    for s in STRATA:
        print(f"    {s:10s}: {float(np.mean(strata == s)):.2%}", flush=True)

    frs = {}
    for M in cand:
        if M == 1:
            continue
        t0 = time.time()
        frs[M] = [build_frontier(pw[i], M, False) for i in range(n_work)]
        print(f"  frontiers M={M} (anchor=False) built ({time.time()-t0:.0f}s)", flush=True)

    def blank():
        return {s: {"size": [], "cov": []} for s in ["overall"] + STRATA}
    acc = {"minCPS": blank(), "bestN": blank(), "oracle": blank()}
    Mstar_hist, Moracle_hist = [], []

    for trial in range(N_TRIALS):
        sel, cal, test = three_folds(name, trial, n_work)
        strata_test = strata[test]
        yt = yw[test]

        qhat = get_qhat_ordinal_aps(coverage_sliding, pw[cal], yw[cal], ALPHA)
        P_sel = sliding_window_predict_set(pw[sel], qhat)
        P_test = sliding_window_predict_set(pw[test], qhat)
        mc_sz = P_test.sum(1).astype(float)
        mc_cv = P_test[np.arange(len(test)), yt].astype(float)

        sel_size_by_M, test_by_M = {}, {}
        sel_size_by_M[1] = float(P_sel.sum(1).mean())
        test_by_M[1] = (mc_sz, mc_cv)
        for M in cand:
            if M == 1:
                continue
            tau = calibrate_tau_region_scan(frs[M], yw, cal, ALPHA)
            ss, _ = region_sizes_cov(frs[M], yw, sel, tau, K)
            sel_size_by_M[M] = float(ss.mean())
            ts, tc = region_sizes_cov(frs[M], yw, test, tau, K)
            test_by_M[M] = (ts, tc)

        base = sel_size_by_M[1]
        Mstar = 1
        best_sel = base
        for M in cand:
            if M == 1:
                continue
            if sel_size_by_M[M] < best_sel - SEL_MARGIN * base:
                best_sel = sel_size_by_M[M]; Mstar = M
        Moracle = min(cand, key=lambda M: float(test_by_M[M][0].mean()))
        Mstar_hist.append(Mstar); Moracle_hist.append(Moracle)

        bn_sz, bn_cv = test_by_M[Mstar]
        or_sz, or_cv = test_by_M[Moracle]

        for tag, sz, cv in [("minCPS", mc_sz, mc_cv), ("bestN", bn_sz, bn_cv), ("oracle", or_sz, or_cv)]:
            for s in ["overall"] + STRATA:
                a, b = strat_mean(sz, cv, strata_test, s)
                acc[tag][s]["size"].append(a); acc[tag][s]["cov"].append(b)

        print(f"  trial {trial}: M*={Mstar} (sel sizes "
              + " ".join(f"{M}:{sel_size_by_M[M]:.2f}" for M in cand)
              + f")  minCPS={mc_sz.mean():.3f} bestN={bn_sz.mean():.3f} oracle={or_sz.mean():.3f}", flush=True)

    def ms(xs):
        a = np.array(xs, float); return float(np.nanmean(a)), float(np.nanstd(a))

    print("\n" + "=" * 96)
    print(f"RESULTS [{name}]  mean +- std over {N_TRIALS} trials")
    print("=" * 96)
    print(f"  selected M* per trial: {dict(Counter(Mstar_hist))}   "
          f"(oracle M: {dict(Counter(Moracle_hist))})")

    for metric, title, fmt in [("size", "MEAN SET SIZE (smaller better)", "{:.3f}"),
                               ("cov", "COVERAGE (target %.2f)" % (1 - ALPHA), "{:.4f}")]:
        print(f"\n  --- {title} ---")
        hdr = f"  {'method':<22}"
        for s in ["overall"] + STRATA:
            hdr += f"{s:>15}"
        print(hdr); print("  " + "-" * (len(hdr) - 2))
        for tag, lbl in [("minCPS", "min-CPS"),
                         ("bestN", "LMO best-of-N (M*)"),
                         ("oracle", "LMO oracle-M (UB)")]:
            line = f"  {lbl:<22}"
            for s in ["overall"] + STRATA:
                m, sd = ms(acc[tag][s][metric])
                line += f"{(fmt.format(m) + '±' + fmt.format(sd)):>15}" if m == m else f"{'--':>15}"
            print(line)

    print("\n  --- % SET-SIZE REDUCTION vs min-CPS ---")
    for tag, lbl in [("bestN", "best-of-N (M*)"), ("oracle", "oracle-M (UB)")]:
        line = f"  {lbl:<22}"
        for s in ["overall"] + STRATA:
            b, _ = ms(acc["minCPS"][s]["size"]); l, _ = ms(acc[tag][s]["size"])
            line += f"{('%+.1f%%' % ((b - l) / b * 100)):>15}" if (b == b and l == l and b > 0) else f"{'--':>15}"
        print(line)
    print("\n  (positive = LMO smaller. best-of-N = deployable, M* chosen on held-out `sel`;")
    print("   oracle-M peeks at test and is an UPPER BOUND only. min-CPS is a candidate,")
    print("   so best-of-N is >= min-CPS in expectation.)")
    print("=" * 96)

if __name__ == "__main__":
    main()
