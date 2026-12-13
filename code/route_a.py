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
    ALPHA, N_TRIALS, SEL_MARGIN, EPS, STRATA,
    calibrate_tau_region_scan, region_sizes_cov, load_any, three_folds,
)
from avocado_multiinterval import compute_strata

def entry_scores(frontier, K):
    masses, region_sets, _ = frontier
    S = np.full(K, np.inf)
    remaining = K
    for l in range(len(region_sets)):
        if remaining == 0:
            break
        prev = masses[l - 1] if l >= 1 else 0.0
        for y in region_sets[l]:
            if S[y - 1] == np.inf:
                S[y - 1] = prev
                remaining -= 1
    return S

def n_components(mask):
    m = mask.astype(np.int8)
    pad = np.zeros((m.shape[0], 1), np.int8)
    d = np.diff(np.concatenate([pad, m, pad], axis=1), axis=1)
    return (d == 1).sum(axis=1).astype(float)

def score_sizes_cov(S_all, labels, idx, qhat):
    Ssub = S_all[idx]
    inset = Ssub <= qhat + EPS
    sizes = inset.sum(1).astype(float)
    cov = inset[np.arange(len(idx)), labels[idx]].astype(float)
    return sizes, cov, n_components(inset)

def project_stats(S_all, labels, idx, qhat, M_out):
    from projection import project_to_budget
    inset = S_all[idx] <= qhat + EPS
    out = np.zeros_like(inset)
    for r in range(inset.shape[0]):
        C = (np.flatnonzero(inset[r]) + 1).tolist()
        if not C:
            out[r, :] = True
            continue
        out[r, np.asarray(project_to_budget(C, M_out)) - 1] = True
    sizes = out.sum(1).astype(float)
    cov = out[np.arange(len(idx)), labels[idx]].astype(float)
    return sizes, cov, n_components(out)

def calibrate_qhat_score(S_all, labels, cal, alpha):
    s = S_all[cal, labels[cal]]
    n = len(cal)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return float(np.sort(s)[k - 1])

def strat_mean(vals, strata_idx, s):
    m = strata_idx == s
    return float(np.mean(vals[m])) if m.any() else float("nan")

def msd(xs):
    a = np.array(xs, float)
    if np.all(np.isnan(a)):
        return float("nan"), float("nan")
    return float(np.nanmean(a)), float(np.nanstd(a))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("N", nargs="?", type=int, default=3)
    args = ap.parse_args()
    name, N = args.dataset, args.N
    cand = list(range(1, N + 1))

    t00 = time.time()
    p, y = load_any(name)
    N_full, K = p.shape

    print("=" * 96, flush=True)
    print(f"ROUTE A (score, Thm-4-backed) vs ROUTE B (region) vs min-CPS  [{name}]", flush=True)
    print(f"  candidates M in {cand}   alpha={ALPHA}   {N_TRIALS} trials (sel/cal/test)", flush=True)
    print("=" * 96, flush=True)

    pw, yw, n_work = p, y, N_full
    if name == "imdb":
        n_work = 10950
        pw, yw = p[:n_work], y[:n_work]
    print(f"  N_full={N_full} K={K}  working set={n_work}", flush=True)

    strata = compute_strata(pw)
    for s in STRATA:
        print(f"    {s:10s}: {float(np.mean(strata == s)):.2%}", flush=True)

    frs, Sm = {}, {}
    for M in cand:
        t0 = time.time()
        anchor_on = (M == 1)
        frs[M] = [build_frontier(pw[i], M, anchor_on) for i in range(n_work)]
        Sm[M] = np.stack([entry_scores(frs[M][i], K) for i in range(n_work)])
        print(f"  M={M} (anchor={anchor_on}): frontiers+scores built ({time.time()-t0:.0f}s)", flush=True)

    acc = {m: {s: {"size": [], "cov": [], "ncomp": []} for s in ["overall"] + STRATA}
           for m in ["mincps", "routeB", "routeA", "routeA_M1",
                     "routeA_projM1", "routeA_projM2", "routeA_projM3"]}
    picks = {"routeA": Counter(), "routeB": Counter()}

    for trial in range(N_TRIALS):
        sel, cal, test = three_folds(name, trial, n_work)
        yt = yw[test]
        st = strata[test]

        qh = get_qhat_ordinal_aps(coverage_sliding, pw[cal], yw[cal], ALPHA)
        P_test = sliding_window_predict_set(pw[test], qh)
        mc_sz = P_test.sum(1).astype(float)
        mc_cv = P_test[np.arange(len(test)), yt].astype(float)
        mc_nc = n_components(P_test)
        base_sel = float(sliding_window_predict_set(pw[sel], qh).sum(1).mean())

        selA, testA = {}, {}
        for M in cand:
            q = calibrate_qhat_score(Sm[M], yw, cal, ALPHA)
            ss, _, _ = score_sizes_cov(Sm[M], yw, sel, q)
            selA[M] = float(ss.mean())
            testA[M] = score_sizes_cov(Sm[M], yw, test, q)

        selB, testB = {1: base_sel}, {1: (mc_sz, mc_cv, mc_nc)}
        for M in cand:
            if M == 1:
                continue
            tau = calibrate_tau_region_scan(frs[M], yw, cal, ALPHA)
            ss, _ = region_sizes_cov(frs[M], yw, sel, tau, K)
            selB[M] = float(ss.mean())
            _sz, _cv = region_sizes_cov(frs[M], yw, test, tau, K)
            testB[M] = (_sz, _cv, np.full(len(_sz), np.nan))

        def pick(sel_size):
            best, Mstar = base_sel, 1
            for M in cand:
                if M == 1:
                    continue
                if sel_size[M] < best - SEL_MARGIN * base_sel:
                    best, Mstar = sel_size[M], M
            return Mstar

        MA, MB = pick(selA), pick(selB)
        picks["routeA"][MA] += 1
        picks["routeB"][MB] += 1

        rows = {
            "mincps":    (mc_sz, mc_cv, mc_nc),
            "routeA":    testA[MA],
            "routeB":    testB[MB],
            "routeA_M1": testA[1],
        }
        qA = calibrate_qhat_score(Sm[MA], yw, cal, ALPHA)
        for Mo in (1, 2, 3):
            rows[f"routeA_projM{Mo}"] = project_stats(Sm[MA], yw, test, qA, Mo)
        for m, (sz, cv, nc) in rows.items():
            acc[m]["overall"]["size"].append(float(sz.mean()))
            acc[m]["overall"]["cov"].append(float(cv.mean()))
            acc[m]["overall"]["ncomp"].append(float(np.nanmean(nc)))
            for s in STRATA:
                acc[m][s]["size"].append(strat_mean(sz, st, s))
                acc[m][s]["cov"].append(strat_mean(cv, st, s))
                acc[m][s]["ncomp"].append(strat_mean(nc, st, s))

        d1 = abs(float(testA[1][0].mean()) - float(mc_sz.mean()))
        print(f"  trial {trial}: A M*={MA} (sel {['%.2f'%selA[m] for m in cand]})  "
              f"B M*={MB} (sel {['%.2f'%selB[m] for m in cand]})  "
              f"| minCPS={mc_sz.mean():.3f} A={testA[MA][0].mean():.3f} "
              f"B={testB[MB][0].mean():.3f} | A(M=1)-minCPS={d1:+.4f}", flush=True)

    print("\n" + "=" * 96)
    print(f"RESULTS [{name}]  mean +- std over {N_TRIALS} trials")
    print("=" * 96)
    print(f"  selected M*:  routeA {dict(picks['routeA'])}   routeB {dict(picks['routeB'])}\n")

    for metric in ["size", "cov", "ncomp"]:
        title = {"size": "MEAN SET SIZE (smaller better)",
                 "cov": "COVERAGE (target 0.90)",
                 "ncomp": "MEAN #COMPONENTS (measured, 1 = contiguous)"}[metric]
        print(f"  --- {title} ---")
        print(f"  {'method':<22}{'overall':>15}{'unimodal':>15}{'weak_mm':>15}{'strong_mm':>15}")
        print("  " + "-" * 80)
        for m in ["mincps", "routeB", "routeA", "routeA_M1",
                  "routeA_projM1", "routeA_projM2", "routeA_projM3"]:
            cells = []
            for s in ["overall"] + STRATA:
                mu, sd = msd(acc[m][s][metric])
                cells.append("--" if np.isnan(mu) else (f"{mu:.4f}±{sd:.4f}" if metric == "cov"
                                                        else f"{mu:.3f}±{sd:.3f}"))
            print(f"  {m:<22}" + "".join(f"{c:>15}" for c in cells))
        print()

    print("  --- % SET-SIZE REDUCTION vs min-CPS (positive = LMO smaller) ---")
    print(f"  {'method':<22}{'overall':>15}{'unimodal':>15}{'weak_mm':>15}{'strong_mm':>15}")
    print("  " + "-" * 80)
    for m in ["routeB", "routeA"]:
        cells = []
        for s in ["overall"] + STRATA:
            b, _ = msd(acc["mincps"][s]["size"])
            v, _ = msd(acc[m][s]["size"])
            cells.append("--" if (np.isnan(b) or np.isnan(v) or b == 0)
                         else f"{100*(b-v)/b:+.1f}%")
        print(f"  {m:<22}" + "".join(f"{c:>15}" for c in cells))

    a1, _ = msd(acc["routeA_M1"]["overall"]["size"])
    mc, _ = msd(acc["mincps"]["overall"]["size"])
    d = abs(a1 - mc)
    print(f"\n  SANITY  Route A @ M=1 vs min-CPS:  {a1:.4f} vs {mc:.4f}   |diff|={d:.4f}  "
          f"-> {'OK (nested, as predicted)' if d < 1e-6 else 'MISMATCH -- entry score suspect!'}")

    rB, _ = msd(acc["routeB"]["overall"]["size"])
    rA, _ = msd(acc["routeA"]["overall"]["size"])
    print(f"\n  VERDICT  min-CPS {mc:.3f} | routeB {rB:.3f} ({100*(mc-rB)/mc:+.1f}%) "
          f"| routeA {rA:.3f} ({100*(mc-rA)/mc:+.1f}%)")
    print(f"  Route A {'STILL BEATS' if rA < mc else 'LOSES TO'} min-CPS.  "
          f"Cost of rigor (A vs B): {rA - rB:+.3f} labels")
    print(f"\n  ({time.time()-t00:.0f}s total)")
    print("=" * 96)

if __name__ == "__main__":
    main()
