from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np

from region_experiment import (
    get_qhat_ordinal_aps, sliding_window_predict_set, coverage_sliding,
    build_frontier,
)
from best_of_n import (
    ALPHA, N_TRIALS, SEL_MARGIN, STRATA, load_any, three_folds,
)
from route_a import (
    entry_scores, calibrate_qhat_score, project_stats, n_components, msd,
)
from avocado_multiinterval import compute_strata

def split_sel(sel):
    h = len(sel) // 2
    return sel[:h], sel[h:]

def deployed_size(S_M, labels, cal_idx, eval_idx, M_out, alpha):
    q = calibrate_qhat_score(S_M, labels, cal_idx, alpha)
    sizes, cov, ncomp = project_stats(S_M, labels, eval_idx, q, M_out)
    return float(sizes.mean()), q

def select_Mstar(Sm, labels, sel, cand, alpha, margin):
    sel_cal, sel_eval = split_sel(sel)
    base, _ = deployed_size(Sm[1], labels, sel_cal, sel_eval, 1, alpha)
    Mstar, best = 1, base
    for M in cand:
        if M == 1:
            continue
        sM, _ = deployed_size(Sm[M], labels, sel_cal, sel_eval, M, alpha)
        if sM < best - margin * base:
            Mstar, best = M, sM
    return Mstar

def strat_cells(acc_ms, strata_test, sizes, cov, ncomp):
    def push(mask, key):
        if mask.any():
            acc_ms[key]["size"].append(float(sizes[mask].mean()))
            acc_ms[key]["cov"].append(float(cov[mask].mean()))
            acc_ms[key]["ncomp"].append(float(np.nanmean(ncomp[mask])))
        else:
            for k in ("size", "cov", "ncomp"):
                acc_ms[key][k].append(np.nan)
    push(np.ones(len(sizes), bool), "overall")
    for s in STRATA:
        push(strata_test == s, s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("N", nargs="?", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    args = ap.parse_args()
    name, N = args.dataset, args.N
    alpha = args.alpha
    cand = list(range(1, N + 1))

    t00 = time.time()
    p, y = load_any(name)
    N_full, K = p.shape
    pw, yw, n_work = p, y, N_full
    if name == "imdb":
        n_work = 10950
        pw, yw = p[:n_work], y[:n_work]

    print("=" * 96, flush=True)
    print(f"CORRECTED PROTOCOL  [{name}]   candidates M in {cand}   "
          f"alpha={alpha}   {N_TRIALS} trials", flush=True)
    print(f"  N_full={N_full} K={K} working={n_work}", flush=True)
    print("  selection uses D_sel only (sel_cal/sel_eval); D_cal used ONLY for the "
          "final deployed q", flush=True)
    print("=" * 96, flush=True)

    strata = compute_strata(pw)
    for s in STRATA:
        print(f"    {s:10s}: {float(np.mean(strata == s)):.2%}", flush=True)

    Sm = {}
    for M in cand:
        t0 = time.time()
        anchor_on = (M == 1)
        frs = [build_frontier(pw[i], M, anchor_on) for i in range(n_work)]
        Sm[M] = np.stack([entry_scores(frs[i], K) for i in range(n_work)])
        print(f"  M={M} (anchor={anchor_on}): scores built ({time.time()-t0:.0f}s)", flush=True)

    methods = ["mincps"] + [f"fixedM{M}" for M in cand] + ["autoMstar"]
    acc = {m: {s: {"size": [], "cov": [], "ncomp": []}
               for s in ["overall"] + STRATA} for m in methods}
    picks = Counter()

    for trial in range(N_TRIALS):
        sel, cal, test = three_folds(name, trial, n_work)
        st = strata[test]

        qh = get_qhat_ordinal_aps(coverage_sliding, pw[cal], yw[cal], alpha)
        P = sliding_window_predict_set(pw[test], qh)
        strat_cells(acc["mincps"], st, P.sum(1).astype(float),
                    P[np.arange(len(test)), yw[test]].astype(float), n_components(P))

        for M in cand:
            q = calibrate_qhat_score(Sm[M], yw, cal, alpha)
            sizes, cov, ncomp = project_stats(Sm[M], yw, test, q, M)
            strat_cells(acc[f"fixedM{M}"], st, sizes, cov, ncomp)

        Mstar = select_Mstar(Sm, yw, sel, cand, alpha, SEL_MARGIN)
        picks[Mstar] += 1
        qA = calibrate_qhat_score(Sm[Mstar], yw, cal, alpha)
        sizes, cov, ncomp = project_stats(Sm[Mstar], yw, test, qA, Mstar)
        strat_cells(acc["autoMstar"], st, sizes, cov, ncomp)

        print(f"  trial {trial}: M*={Mstar}  "
              f"autoMstar size={float(sizes.mean()):.3f} cov={float(cov.mean()):.3f}",
              flush=True)

    print("\n" + "=" * 96)
    print(f"RESULTS [{name}]  mean +/- std over {N_TRIALS} trials")
    print(f"  M* selection frequency (auto):  {dict(picks)}   "
          f"Pr(M*=1)={picks[1]/N_TRIALS:.2f} "
          f"Pr(M*=2)={picks[2]/N_TRIALS:.2f} Pr(M*=3)={picks.get(3,0)/N_TRIALS:.2f}")
    print("=" * 96)

    for metric, title in [("size", "MEAN SET SIZE (smaller better)"),
                          ("cov", "COVERAGE (target 0.90)"),
                          ("ncomp", "MEAN #COMPONENTS (1 = contiguous)")]:
        print(f"\n  --- {title} ---")
        print(f"  {'method':<14}{'overall':>16}{'unimodal':>16}{'weak_mm':>16}{'strong_mm':>16}")
        print("  " + "-" * 78)
        for m in methods:
            cells = []
            for s in ["overall"] + STRATA:
                mu, sd = msd(acc[m][s][metric])
                fmt = "%.4f+-%.4f" if metric == "cov" else "%.3f+-%.3f"
                cells.append("--" if np.isnan(mu) else fmt % (mu, sd))
            print(f"  {m:<14}" + "".join(f"{c:>16}" for c in cells))

    print("\n  --- % SET-SIZE REDUCTION vs min-CPS (positive = LMO smaller) ---")
    print(f"  {'method':<14}{'overall':>16}{'unimodal':>16}{'weak_mm':>16}{'strong_mm':>16}")
    print("  " + "-" * 78)
    for m in methods[1:]:
        cells = []
        for s in ["overall"] + STRATA:
            b, _ = msd(acc["mincps"][s]["size"])
            v, _ = msd(acc[m][s]["size"])
            cells.append("--" if (np.isnan(b) or np.isnan(v) or b == 0)
                         else f"{100*(b-v)/b:+.1f}%")
        print(f"  {m:<14}" + "".join(f"{c:>16}" for c in cells))

    print("\n  SANITY  coverage of every fixed-M and auto-M* predictor (target ~0.90):")
    for m in [f"fixedM{M}" for M in cand] + ["autoMstar"]:
        mu, _ = msd(acc[m]["overall"]["cov"])
        print(f"    {m:<12} coverage={mu:.4f}  {'OK' if mu >= 0.88 else 'CHECK'}")
    print(f"\n  ({time.time()-t00:.0f}s total)")
    print("=" * 96)

if __name__ == "__main__":
    main()
