from __future__ import annotations
import os as _os; _DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "data")

import argparse
import numpy as np

from dp import solve_dp
from projection import components, project_to_budget
from avocado_multiinterval import compute_strata

ALPHA = 0.10
SEED = 0
EPS = 1e-12
F_CAL = 0.50
STRATA = ["unimodal", "weak_mm", "strong_mm"]

def get_qhat_ordinal_aps(prediction_function, cal_scores, cal_labels, alpha, tol=1e-6):
    n = cal_scores.shape[0]
    left, right = 0, 1
    target_coverage = np.ceil((n + 1) * (1 - alpha)) / n
    best_q = right
    while right - left > tol:
        mid = (left + right) / 2
        coverage = prediction_function(cal_scores, cal_labels, mid)
        if coverage >= target_coverage:
            best_q = mid
            right = mid
        else:
            left = mid
    return best_q

def sliding_window_predict_set(val_scores, qhat):
    N, K = val_scores.shape
    P = np.zeros((N, K), dtype=bool)
    for i in range(N):
        f = val_scores[i]
        y_star = np.argmax(f)
        prefix = np.zeros(K + 1)
        for j in range(K):
            prefix[j + 1] = prefix[j] + f[j]
        best_len = float('inf')
        best_l = best_u = -1
        l = 0
        for u in range(y_star, K):
            while l <= y_star:
                prob_sum = prefix[u + 1] - prefix[l]
                score = prob_sum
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

def coverage_sliding(val_scores, val_labels, qhat):
    sets = sliding_window_predict_set(val_scores, qhat)
    return sets[np.arange(val_labels.shape[0]), val_labels].mean()

def build_frontier(p, M, anchor_on):
    anchor = int(np.argmax(p)) + 1 if anchor_on else None
    res = solve_dp(p, M, gamma=0.0, anchor=anchor)
    region_sets = [set(r) for r in res.regions]
    return res.mass, region_sets, res.regions

def frontier_region_at(masses, region_lists, tau):
    l = int(np.searchsorted(masses, tau - EPS, side="left"))
    if l > len(region_lists) - 1:
        l = len(region_lists) - 1
    return region_lists[l], l

def precompute(probs, M, anchor_on):
    return [build_frontier(probs[i], M, anchor_on) for i in range(len(probs))]

def coverage_region(frontiers, labels, idx, tau):
    c = 0
    for i in idx:
        masses, region_sets, _ = frontiers[i]
        l = int(np.searchsorted(masses, tau - EPS, side="left"))
        if l > len(region_sets) - 1:
            l = len(region_sets) - 1
        if (int(labels[i]) + 1) in region_sets[l]:
            c += 1
    return c / len(idx)

def calibrate_tau_region(frontiers, labels, cal, alpha, tol=1e-6):
    n = len(cal)
    target = np.ceil((n + 1) * (1 - alpha)) / n
    lo, hi, best = 0.0, 1.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if coverage_region(frontiers, labels, cal, mid) >= target:
            best = mid
            hi = mid
        else:
            lo = mid
    return best

def eval_region(frontiers, labels, test, strata_test, tau, K, M_out=None):
    sizes = np.empty(len(test))
    covered = np.empty(len(test))
    for t, i in enumerate(test):
        masses, _, region_lists = frontiers[i]
        region, _ = frontier_region_at(masses, region_lists, tau)
        region = list(region)
        if M_out is not None and len(components(region)) > M_out:
            region = project_to_budget(region, M_out)
        sizes[t] = len(region)
        covered[t] = (int(labels[i]) + 1) in set(region)
    return stratified(sizes, covered, strata_test)

def stratified(sizes, covered, strata_test):
    def stats(mask):
        n = int(mask.sum())
        if n == 0:
            return dict(n=0, cov=float("nan"), size=float("nan"))
        return dict(n=n, cov=float(covered[mask].mean()), size=float(sizes[mask].mean()))
    out = {"overall": stats(np.ones(len(sizes), dtype=bool))}
    for s in STRATA:
        out[s] = stats(strata_test == s)
    return out

def load_dataset(name):
    if name == "avocado":
        from avocado_multiinterval import load_avocado
        probs, labels = load_avocado()
    elif name == "dew":
        base = _os.path.join(_DATA, "date_estimation", "full")
        probs = np.load(f"{base}/scores.npy").astype(np.float64)
        labels = np.load(f"{base}/labels.npy")
    elif name == "yearguessr":
        base = _os.path.join(_DATA, "yearguessr", "full")
        probs = np.load(f"{base}/scores.npy").astype(np.float64)
        labels = np.load(f"{base}/labels.npy")
    elif name == "flightprice":
        base = _os.path.join(_DATA, "flightPrice")
        probs = np.load(f"{base}/scores.npy").astype(np.float64)
        labels = np.load(f"{base}/labels.npy")
    elif name == "flightpriceall":
        base = _os.path.join(_DATA, "filghtPriceAll", "files")
        probs = np.load(f"{base}/score.npy").astype(np.float64)
        labels = np.load(f"{base}/label.npy")
    else:
        raise ValueError(name)
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).ravel()
    rs = probs.sum(1)
    if not np.allclose(rs, 1.0, atol=1e-2):
        e = np.exp(probs - probs.max(1, keepdims=True))
        probs = e / e.sum(1, keepdims=True)
    return probs.astype(np.float64), labels.astype(int)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["avocado", "dew", "yearguessr",
                                        "flightprice", "flightpriceall"])
    args = ap.parse_args()

    print("=" * 78)
    print(f"REGION-CALIBRATED EXPERIMENT [{args.dataset}]  alpha={ALPHA}")
    print("  baseline = verbatim ocp.py;  LMO = DP region + binary-search tau")
    print("=" * 78)

    probs, labels = load_dataset(args.dataset)
    N, K = probs.shape
    print(f"  shape=({N},{K}); labels in [{labels.min()},{labels.max()}]", flush=True)

    print("  computing multimodality strata ...", flush=True)
    strata = compute_strata(probs)
    for s in STRATA:
        print(f"    {s:10s}: {float(np.mean(strata == s)):.2%}")

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(N)
    n_cal = int(F_CAL * N)
    cal, test = idx[:n_cal], idx[n_cal:]
    strata_test = strata[test]
    test_labels = labels[test]
    print(f"  split: cal={len(cal)}  test={len(test)}", flush=True)

    results = {}

    print("\n  [1] min-CPS (orig ocp.py) calibrating ...", flush=True)
    ocp_qhat = get_qhat_ordinal_aps(coverage_sliding, probs[cal], labels[cal], ALPHA)
    ocp_sets = sliding_window_predict_set(probs[test], ocp_qhat)
    ocp_sizes = ocp_sets.sum(1).astype(float)
    ocp_cov = ocp_sets[np.arange(len(test_labels)), test_labels].astype(float)
    results["min-CPS (orig)"] = stratified(ocp_sizes, ocp_cov, strata_test)
    print(f"      qhat={ocp_qhat:.4f}  cov={results['min-CPS (orig)']['overall']['cov']:.4f}"
          f"  size={results['min-CPS (orig)']['overall']['size']:.3f}", flush=True)

    configs = [
        ("M=1+anchor (region)", 1, True, None),
        ("LMO-CPS (M=2, region)", 2, False, None),
        ("LMO-CPS (M=2,M'=2)", 2, False, 2),
        ("LMO-CPS (M=3, region)", 3, False, None),
        ("LMO-CPS (M=4, region)", 4, False, None),
    ]
    frontier_cache = {}
    for name, M, anc, mo in configs:
        key = (M, anc)
        if key not in frontier_cache:
            print(f"\n  precomputing DP frontiers (M={M}, anchor={anc}) for all {N} ...",
                  flush=True)
            frontier_cache[key] = precompute(probs, M, anc)
        fr = frontier_cache[key]
        tau = calibrate_tau_region(fr, labels, cal, ALPHA)
        res = eval_region(fr, labels, test, strata_test, tau, K, M_out=mo)
        results[name] = res
        print(f"  [{name}] tau={tau:.4f}  cov={res['overall']['cov']:.4f}"
              f"  size={res['overall']['size']:.3f}", flush=True)

    print("\n  --- REDUCTION CHECK: ocp vs region-M1anchor at ocp's qhat ---")
    fr1 = frontier_cache[(1, True)]
    exact = 0
    dsize = 0.0
    reg_sizes = np.empty(len(test))
    for t, i in enumerate(test):
        masses, _, region_lists = fr1[i]
        region, _ = frontier_region_at(masses, region_lists, ocp_qhat)
        rmask = np.zeros(K, dtype=bool)
        for y in region:
            rmask[y - 1] = True
        reg_sizes[t] = rmask.sum()
        if np.array_equal(rmask, ocp_sets[t]):
            exact += 1
        dsize += abs(rmask.sum() - ocp_sets[t].sum())
    print(f"    exact_set_match = {exact/len(test):.2%}   "
          f"mean|dsize| = {dsize/len(test):.4f}   "
          f"ocp_size={ocp_sizes.mean():.3f}  region_size={reg_sizes.mean():.3f}")

    methods = ["min-CPS (orig)", "M=1+anchor (region)",
               "LMO-CPS (M=2, region)", "LMO-CPS (M=2,M'=2)",
               "LMO-CPS (M=3, region)", "LMO-CPS (M=4, region)"]

    def table(metric, title, fmt):
        print(f"\n  --- {title} ---")
        hdr = f"  {'method':<24} {'overall':>9}"
        for s in STRATA:
            hdr += f" {s:>11}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for m in methods:
            r = results[m]
            line = f"  {m:<24} {fmt.format(r['overall'][metric]):>9}"
            for s in STRATA:
                v = r[s][metric]
                line += f" {fmt.format(v):>11}" if v == v else f" {'--':>11}"
            print(line)

    print("\n" + "=" * 78)
    print("RESULTS")
    print("=" * 78)
    table("cov", "Coverage (>= %.2f)" % (1 - ALPHA), "{:.3f}")
    table("size", "Average set size (smaller is better)", "{:.2f}")

    base = results["min-CPS (orig)"]
    print("\n  --- PERCENT set-size reduction vs min-CPS (orig) ---")
    hdr = f"  {'method':<24} {'overall':>9}"
    for s in STRATA:
        hdr += f" {s:>11}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for m in ["LMO-CPS (M=2, region)", "LMO-CPS (M=2,M'=2)",
              "LMO-CPS (M=3, region)", "LMO-CPS (M=4, region)"]:
        line = f"  {m:<24}"
        for s in ["overall"] + STRATA:
            b, l = base[s]["size"], results[m][s]["size"]
            if b == b and l == l and b > 0:
                line += f" {(b - l) / b * 100:>+10.1f}%"
            else:
                line += f" {'--':>11}"
        print(line)
    print("\n  (positive % = LMO smaller than min-CPS; strong_mm is the target regime)")

if __name__ == "__main__":
    main()
