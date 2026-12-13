from __future__ import annotations

import argparse
import time
import numpy as np

from best_of_n import ALPHA, N_TRIALS, STRATA, load_any, three_folds
from region_experiment import sliding_window_predict_set
from route_a import n_components, msd
from avocado_multiinterval import compute_strata

LAMBDAS = [0.0, 0.001] + [round(0.003 + 0.002 * k, 3) for k in range(9)]

def mincps_rcps_predict(val_scores, qhat, lam):
    N, K = val_scores.shape
    P = np.zeros((N, K), dtype=bool)
    for i in range(N):
        f = val_scores[i]
        y_star = int(np.argmax(f))
        prefix = np.zeros(K + 1)
        for j in range(K):
            prefix[j + 1] = prefix[j] + f[j]
        best_len = float("inf")
        best_l = best_u = -1
        l = 0
        for u in range(y_star, K):
            while l <= y_star:
                prob_sum = prefix[u + 1] - prefix[l]
                dist_penalty = abs(y_star - l) + abs(y_star - u)
                score = prob_sum - lam * dist_penalty
                if y_star >= l and y_star <= u and score >= qhat:
                    if u - l < best_len:
                        best_len = u - l
                        best_l, best_u = l, u
                if score >= qhat:
                    l += 1
                else:
                    break
        if best_l != -1 and best_u != -1:
            P[i, best_l:best_u + 1] = True
        else:
            P[i, 0:K] = True
    return P

def get_qhat(pw, yw, idx, lam, alpha):
    cs, cl = pw[idx], yw[idx]
    n = len(idx)
    target = np.ceil((n + 1) * (1 - alpha)) / n
    left, right, best = 0.0, 1.0, 1.0
    for _ in range(40):
        if right - left <= 1e-6:
            break
        mid = (left + right) / 2
        P = mincps_rcps_predict(cs, mid, lam)
        cov = float(P[np.arange(n), cl].mean())
        if cov >= target:
            best = mid; right = mid
        else:
            left = mid
    return best

def deployed(pw, yw, cal, test, lam, alpha):
    q = get_qhat(pw, yw, cal, lam, alpha)
    P = mincps_rcps_predict(pw[test], q, lam)
    sizes = P.sum(1).astype(float)
    cov = P[np.arange(len(test)), yw[test]].astype(float)
    return sizes, cov, n_components(P), q

def split_sel(sel):
    h = len(sel) // 2
    return sel[:h], sel[h:]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--sub", type=int, default=0,
                    help="subsample the tuning fold for lam selection (0=full)")
    ap.add_argument("--alpha", type=float, default=ALPHA,
                    help="miscoverage level (default 0.10; E3-lite uses 0.05, 0.01)")
    ap.add_argument("--force-lam", type=float, default=None,
                    help="report min-RCPS at THIS fixed lambda (mean+-std+cov); "
                         "grid becomes {0, force_lam}")
    args = ap.parse_args()
    name = args.dataset
    alpha = args.alpha
    grid = LAMBDAS if args.force_lam is None else [0.0, float(args.force_lam)]

    t00 = time.time()
    p, y = load_any(name)
    N_full, K = p.shape
    pw, yw, n_work = p, y, N_full
    if name == "imdb":
        n_work = 10950
        pw, yw = p[:n_work], y[:n_work]

    print("=" * 92, flush=True)
    print(f"min-RCPS (E0)  [{name}]  lam grid={LAMBDAS}  alpha={alpha}  {N_TRIALS} trials", flush=True)
    print(f"  N_full={N_full} K={K} working={n_work}", flush=True)
    print("=" * 92, flush=True)

    rng = np.random.default_rng(7)
    sub = pw[rng.choice(n_work, min(200, n_work), replace=False)]
    for q in (0.5, 0.8, 0.95):
        a = mincps_rcps_predict(sub, q, 0.0)
        b = sliding_window_predict_set(sub, q)
        assert int((a != b).sum()) == 0, f"lam=0 != min-CPS at q={q}"
    print("  lam=0 reduction check: bit-identical to released min-CPS  OK", flush=True)

    strata = compute_strata(pw)
    from collections import Counter
    pos = list(grid)

    if args.force_lam is not None:
        L = float(args.force_lam)
        fs_all, fc_all, fn_all, s0_all = [], [], [], []
        for trial in range(N_TRIALS):
            sel, cal, test = three_folds(name, trial, n_work)
            sizes, cov, ncomp, q = deployed(pw, yw, cal, test, L, alpha)
            s0, _, _, _ = deployed(pw, yw, cal, test, 0.0, alpha)
            fs_all.append(float(sizes.mean())); fc_all.append(float(cov.mean()))
            fn_all.append(float(np.nanmean(ncomp))); s0_all.append(float(s0.mean()))
        fs, fss = msd(fs_all); fc, _ = msd(fc_all); fn, _ = msd(fn_all); s0m, _ = msd(s0_all)
        print(f"\n  >>> FORCED lambda={L}:  size={fs:.4f} +- {fss:.4f}  cov={fc:.4f}"
              f"  ncomp={fn:.3f}  (ratio vs min-CPS {fs/s0m:.3f}x)", flush=True)
        print(f"\n  ({time.time()-t00:.0f}s total)"); print("=" * 92); return

    fold_size, fold_cov, fold_ncomp, fold_lam, mincps_size = [], [], [], [], []
    for trial in range(N_TRIALS):
        sel, cal, test = three_folds(name, trial, n_work)
        sc, se = split_sel(sel)
        best_lam, best = pos[0], float("inf")
        for lam in pos:
            qs = get_qhat(pw, yw, sc, lam, alpha)
            Ps = mincps_rcps_predict(pw[se], qs, lam)
            ssz = float(Ps.sum(1).mean())
            if ssz < best:
                best, best_lam = ssz, lam
        sizes, cov, ncomp, q = deployed(pw, yw, cal, test, best_lam, alpha)
        s0, _, _, _ = deployed(pw, yw, cal, test, 0.0, alpha)
        fold_size.append(float(sizes.mean())); fold_cov.append(float(cov.mean()))
        fold_ncomp.append(float(np.nanmean(ncomp))); fold_lam.append(best_lam)
        mincps_size.append(float(s0.mean()))
        print(f"  trial {trial}: lambda*={best_lam}  size={sizes.mean():.4f} cov={cov.mean():.4f}", flush=True)

    print("\n" + "=" * 92)
    print(f"RESULTS [{name}]  min-RCPS  (lambda selected on D_tune, per fold)  alpha={alpha}")
    print("=" * 92)
    sm, ss = msd(fold_size); cm, _ = msd(fold_cov); nm, _ = msd(fold_ncomp); s0m, _ = msd(mincps_size)
    print(f"  lambda* selection frequency (D_tune): {dict(Counter(fold_lam))}")
    print(f"  min-CPS (lambda=0):  size={s0m:.4f}")
    print(f"  min-RCPS (D_tune-selected lambda (full grid, may be 0)):  size={sm:.4f} +- {ss:.4f}  cov={cm:.4f}  ncomp={nm:.3f}")
    if s0m:
        print(f"  reduction vs min-CPS: {100*(s0m - sm)/s0m:+.2f}%")
    print(f"\n  ({time.time()-t00:.0f}s total)")
    print("=" * 92)

if __name__ == "__main__":
    main()
