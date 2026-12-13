from __future__ import annotations

import argparse
import time

import numpy as np

from region_experiment import (
    get_qhat_ordinal_aps, sliding_window_predict_set, coverage_sliding,
)
from best_of_n import ALPHA, N_TRIALS, STRATA, load_any, three_folds, PERM_DS
from avocado_multiinterval import compute_strata

def conformal_qhat(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return float(np.sort(scores)[k - 1])

def naive_cdf_scores(cal_scores, cal_labels):
    cumsum = cal_scores.cumsum(axis=1)
    argmaxes = cal_scores.argmax(axis=1)
    idx = np.arange(cal_scores.shape[0])
    maxes = cumsum[idx, argmaxes]
    return np.abs(maxes - cumsum[idx, cal_labels])

def naive_cdf_predict(val_scores, qhat):
    cumsum = val_scores.cumsum(axis=1)
    argmaxes = val_scores.argmax(axis=1)
    maxes = cumsum[np.arange(val_scores.shape[0]), argmaxes]
    return (cumsum >= (maxes[:, None] - qhat)) & (cumsum <= (maxes[:, None] + qhat))

def _aps_greedy_order(f):
    K = len(f)
    lo = hi = int(np.argmax(f))
    order = [lo]
    while len(order) < K:
        left = f[lo - 1] if lo - 1 >= 0 else -np.inf
        right = f[hi + 1] if hi + 1 < K else -np.inf
        if right >= left:
            hi += 1; order.append(hi)
        else:
            lo -= 1; order.append(lo)
    order = np.asarray(order)
    tail = np.zeros(K, dtype=np.float64)
    acc = 0.0
    for t in range(K - 2, -1, -1):
        acc += float(f[order[t + 1]])
        tail[t] = acc
    return order, tail

def _entry_tail(tail, t):
    return 1.0 if t == 0 else tail[t - 1]

def ordinal_aps_scores(cal_scores, cal_labels):
    n = cal_scores.shape[0]
    s = np.empty(n)
    for i in range(n):
        order, tail = _aps_greedy_order(cal_scores[i])
        t = int(np.where(order == cal_labels[i])[0][0])
        s[i] = _entry_tail(tail, t)
    return s

def ordinal_aps_qhat(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return -np.inf
    return float(np.sort(scores)[::-1][k - 1])

def ordinal_aps_predict(val_scores, qhat):
    N, K = val_scores.shape
    P = np.zeros((N, K), dtype=bool)
    for i in range(N):
        order, tail = _aps_greedy_order(val_scores[i])
        ent = np.empty(K)
        ent[0] = 1.0
        ent[1:] = tail[:-1]
        t = int(np.searchsorted(-ent, -qhat, side="right")) - 1
        P[i, order[:max(t, 0) + 1]] = True
    return P

class ChakrabortyOrdinal:

    def __init__(self, mode: str = "marginal"):
        assert mode in ("marginal", "conditional")
        self.mode = mode

    def fit(self, cal_scores, cal_labels):
        cal_scores = np.asarray(cal_scores, dtype=float)
        cal_labels = np.asarray(cal_labels, dtype=int)
        n, K = cal_scores.shape
        self.K = K
        if self.mode == "marginal":
            self._sorted_true = np.sort(cal_scores[np.arange(n), cal_labels])
        else:
            self._sorted_per_class = []
            for y in range(K):
                idx = (cal_labels == y)
                s_y = cal_scores[idx, y] if idx.any() else np.empty((0,), float)
                self._sorted_per_class.append(np.sort(s_y))
            self.n_per_class = np.array([len(a) for a in self._sorted_per_class])
        return self

    def p_values(self, val_scores):
        V, K = val_scores.shape
        p = np.empty_like(val_scores, dtype=float)
        if self.mode == "marginal":
            arr = self._sorted_true
            n = arr.shape[0]
            for y in range(K):
                le = np.searchsorted(arr, val_scores[:, y], side="right")
                p[:, y] = (le + 1) / (n + 1)
        else:
            for y in range(K):
                arr = self._sorted_per_class[y]
                n_y = arr.shape[0]
                if n_y == 0:
                    p[:, y] = 1.0
                    continue
                le = np.searchsorted(arr, val_scores[:, y], side="right")
                p[:, y] = (le + 1) / (n_y + 1)
        return p

    def predict_ops(self, val_scores, alpha):
        good = self.p_values(val_scores) > alpha
        empty = ~good.any(axis=1)
        good[empty, :] = True
        return good

    def predict_opi(self, val_scores, alpha):
        good = self.predict_ops(val_scores, alpha)
        V, K = good.shape
        S = np.zeros_like(good)
        lo = np.argmax(good, axis=1)
        hi = K - 1 - np.argmax(np.flip(good, axis=1), axis=1)
        for r in range(V):
            S[r, lo[r]:hi[r] + 1] = True
        return S

def lac_predict(val_scores, cal_scores, cal_labels, alpha):
    n = len(cal_labels)
    cal_true = np.sort(cal_scores[np.arange(n), cal_labels])
    m = int(np.floor(alpha * (n + 1) - 1)) + 1
    if m < 1:
        return np.ones_like(val_scores, dtype=bool)
    if m > n:
        return np.zeros_like(val_scores, dtype=bool)
    thr = cal_true[m - 1]
    mask = val_scores >= thr
    empty = ~mask.any(axis=1)
    mask[empty, :] = True
    return mask

def project_mask(mask, M_out):
    from projection import project_to_budget
    out = np.zeros_like(mask)
    K = mask.shape[1]
    for i in range(mask.shape[0]):
        C = (np.flatnonzero(mask[i]) + 1).tolist()
        if not C:
            out[i, :] = True
            continue
        out[i, np.asarray(project_to_budget(C, M_out)) - 1] = True
    return out

class WeightedCRPredictor:

    def __init__(self, hy):
        self.hy = hy / np.max(hy)
        self.num_classes = hy.size

    def get_prediction_set_bounds(self, fyx, lambda_val):
        sy = self.hy * fyx
        threshold = 1 - lambda_val
        index_max = int(np.argmax(sy))
        s = sy[index_max]
        l = u = index_max
        while s < threshold:
            if l - 1 >= 0 and u + 1 <= self.num_classes - 1:
                if sy[l - 1] >= sy[u + 1]:
                    l -= 1; s += sy[l]
                else:
                    u += 1; s += sy[u]
            elif l - 1 >= 0:
                l -= 1; s += sy[l]
            elif u + 1 <= self.num_classes - 1:
                u += 1; s += sy[u]
            else:
                break
        while sy[l] == 0 and l < u:
            l += 1
        while sy[u] == 0 and l < u:
            u -= 1
        return l, u

    def calc_loss(self, fyx, y, lambda_val):
        lo, hi = self.get_prediction_set_bounds(fyx, lambda_val)
        return 0.0 if (lo <= y <= hi) else self.hy[int(y)]

    def find_lambda(self, fyxs, ys, alpha):
        n = fyxs.shape[0]
        threshold = (n + 1.0) / n * alpha - 1.0 / n
        cur, delta = 0.5, 0.5
        while delta > 0.0005:
            total = 0.0
            for i in range(n):
                total += self.calc_loss(fyxs[i, :], ys[i], cur)
            avg = total / n
            if avg > threshold:
                cur -= delta / 2
            elif avg < threshold:
                cur += delta / 2
            else:
                break
            delta /= 2
        return cur

    def predict_mask(self, val_scores, lam):
        N, K = val_scores.shape
        P = np.zeros((N, K), dtype=bool)
        for i in range(N):
            lo, hi = self.get_prediction_set_bounds(val_scores[i], lam)
            P[i, lo:hi + 1] = True
        return P

def mask_stats(mask, y_test):
    sizes = mask.sum(1).astype(float)
    cov = mask[np.arange(len(y_test)), y_test].astype(float)
    return sizes, cov

def n_components(mask):
    m = mask.astype(np.int8)
    pad = np.zeros((m.shape[0], 1), np.int8)
    d = np.diff(np.concatenate([pad, m, pad], axis=1), axis=1)
    return (d == 1).sum(axis=1).astype(float)

def strat_mean(vals, strata_idx, s):
    m = strata_idx == s
    return float(np.mean(vals[m])) if m.any() else float("nan")

def msd(xs):
    a = np.array(xs, float)
    if np.all(np.isnan(a)):
        return float("nan"), float("nan")
    return float(np.nanmean(a)), float(np.nanstd(a))

METHODS = ["mincps", "naive_cdf", "ordinal_aps", "wcrc",
           "opi_marginal", "opi_conditional", "ops_marginal", "ops_conditional",
           "ops_marginal_M1", "ops_marginal_M2", "ops_marginal_M3"]

def run_trial(pw, yw, cal, test, K, alpha):
    out = {}
    Pc, yc = pw[cal], yw[cal]
    Pt, yt = pw[test], yw[test]

    def add(name, mask):
        sz, cv = mask_stats(mask, yt)
        out[name] = (sz, cv, n_components(mask))

    qh = get_qhat_ordinal_aps(coverage_sliding, Pc, yc, alpha)
    add("mincps", sliding_window_predict_set(Pt, qh))

    q = conformal_qhat(naive_cdf_scores(Pc, yc), alpha)
    add("naive_cdf", naive_cdf_predict(Pt, q))

    q = ordinal_aps_qhat(ordinal_aps_scores(Pc, yc), alpha)
    add("ordinal_aps", ordinal_aps_predict(Pt, q))

    w = WeightedCRPredictor(np.ones(K, dtype=float))
    lam = w.find_lambda(Pc, yc, alpha)
    add("wcrc", w.predict_mask(Pt, lam))

    n_empty = 0
    for mode in ("marginal", "conditional"):
        ch = ChakrabortyOrdinal(mode=mode).fit(Pc, yc)
        ops = ch.predict_ops(Pt, alpha)
        add(f"ops_{mode}", ops)
        add(f"opi_{mode}", ch.predict_opi(Pt, alpha))
        if mode == "marginal":
            lac = lac_predict(Pt, Pc, yc, alpha)
            out["_lac_matches_ops"] = bool((lac == ops).all())
            for M_out in (1, 2, 3):
                add(f"ops_marginal_M{M_out}", project_mask(ops, M_out))
        else:
            n_empty = int((ch.n_per_class == 0).sum())
            out["_n_per_class"] = ch.n_per_class
    out["_n_empty_classes"] = n_empty
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    args = ap.parse_args()
    name = args.dataset

    t00 = time.time()
    p, y = load_any(name)
    N_full, K = p.shape

    print("=" * 100, flush=True)
    print(f"ORDINAL-CP BASELINES under OUR protocol  [{name}]", flush=True)
    print(f"  alpha={args.alpha}  {args.trials} trials  folds = sel/cal/test thirds "
          f"(calibrate on cal, report on test)", flush=True)
    print("=" * 100, flush=True)

    n_work = (len(np.load(f"{PERM_DS[name][2]}/perm_trial0.npy"))
              if name in PERM_DS else N_full)
    pw, yw = p[:n_work], y[:n_work]
    print(f"  N_full={N_full} K={K}  working set={n_work}"
          f"{'  (paper subsample)' if n_work < N_full else ''}", flush=True)

    strata = compute_strata(pw)
    for s in STRATA:
        print(f"    {s:10s}: {float(np.mean(strata == s)):.2%}", flush=True)

    acc = {m: {s: {"size": [], "cov": [], "ncomp": []} for s in ["overall"] + STRATA}
           for m in METHODS}
    empties, npc_last, lac_ok = [], None, []

    for trial in range(args.trials):
        t0 = time.time()
        sel, cal, test = three_folds(name, trial, n_work)
        yt, st = yw[test], strata[test]
        res = run_trial(pw, yw, cal, test, K, args.alpha)
        empties.append(res["_n_empty_classes"])
        npc_last = res["_n_per_class"]
        lac_ok.append(res["_lac_matches_ops"])

        for m in METHODS:
            sz, cv, nc = res[m]
            acc[m]["overall"]["size"].append(float(sz.mean()))
            acc[m]["overall"]["cov"].append(float(cv.mean()))
            acc[m]["overall"]["ncomp"].append(float(nc.mean()))
            for s in STRATA:
                acc[m][s]["size"].append(strat_mean(sz, st, s))
                acc[m][s]["cov"].append(strat_mean(cv, st, s))
                acc[m][s]["ncomp"].append(strat_mean(nc, st, s))

        print(f"  trial {trial} [{time.time()-t0:.0f}s]  " + "  ".join(
            f"{m}={res[m][0].mean():.1f}/{res[m][1].mean():.3f}" for m in METHODS),
            flush=True)

    print("\n" + "=" * 100)
    print(f"RESULTS [{name}]  mean +- std over {args.trials} trials")
    print("=" * 100)
    for metric, title, fmt in [
            ("size", "MEAN SET SIZE (smaller better)", "{:.3f}±{:.3f}"),
            ("cov", "COVERAGE (target %.2f)" % (1 - args.alpha), "{:.4f}±{:.4f}"),
            ("ncomp", "MEAN #COMPONENTS (1 = contiguous)", "{:.3f}±{:.3f}")]:
        print(f"  --- {title} ---")
        print(f"  {'method':<18}{'overall':>16}{'unimodal':>16}{'weak_mm':>16}{'strong_mm':>16}")
        print("  " + "-" * 82)
        for m in METHODS:
            cells = []
            for s in ["overall"] + STRATA:
                mu, sd = msd(acc[m][s][metric])
                cells.append("--" if np.isnan(mu) else fmt.format(mu, sd))
            print(f"  {m:<18}" + "".join(f"{c:>16}" for c in cells))
        print()

    print("  --- OPS-marginal == LAC (threshold rule) ---")
    print(f"  masks identical on {sum(lac_ok)}/{len(lac_ok)} trials"
          f"  ->  {'CONFIRMED' if all(lac_ok) else 'MISMATCH -- claim is wrong'}")
    print("  (so the only prior non-contiguous ordinal method ignores the label"
          " ordering entirely)\n")

    print("  --- CLASS-CONDITIONAL CALIBRATION DIAGNOSTIC ---")
    print(f"  K={K}   calibration fold size={len(three_folds(name, 0, n_work)[1])}")
    print(f"  classes with ZERO calibration samples: {np.mean(empties):.1f} / {K} "
          f"({np.mean(empties)/K:.1%})")
    if npc_last is not None:
        nz = npc_last[npc_last > 0]
        print(f"  n_y over non-empty classes: min={nz.min()} median={int(np.median(nz))} "
              f"max={nz.max()}   (Chakraborty et al. evaluate at K=3,4)")
        for thr in (5, 10, 30):
            print(f"    classes with n_y < {thr:3d}: {int((npc_last < thr).sum())} / {K}")

    print(f"\n  ({time.time()-t00:.0f}s total)")
    print("=" * 100)

if __name__ == "__main__":
    main()
