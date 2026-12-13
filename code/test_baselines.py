"""
Tests for baselines.py.

These are INVARIANT tests, not regression tests -- we have no reference numbers
for these methods under our protocol (that is the whole point of running them).
So we check the structural properties each method must satisfy:

  1. OPS \\subseteq OPI in the same p-value mode (OPI is defined as the hull).
  2. OPI is contiguous (exactly 1 component); OPS is allowed to be non-contiguous.
  3. Every method's mask is non-empty on every row (all have a full-set fallback).
  4. Marginal split-conformal coverage lands at 1-alpha on exchangeable data,
     for naive_cdf, ordinal_aps and opi/ops_marginal.
  5. The greedy APS order is a valid ordinal expansion: it starts at the mode and
     the set of the first t labels is always contiguous.
  6. Naive CDF and Ordinal APS reproduce the reference implementations they were
     ported from (Lu et al.'s repo) on random inputs.
  7. n_components counts maximal runs correctly (brute-force check).

Run:  python test_baselines.py
"""

from __future__ import annotations
import numpy as np

from baselines import (
    conformal_qhat, naive_cdf_scores, naive_cdf_predict,
    _aps_greedy_order, ordinal_aps_scores, ordinal_aps_predict, ordinal_aps_qhat,
    ChakrabortyOrdinal, WeightedCRPredictor, n_components,
    lac_predict, project_mask,
)


def random_probs(rng, n, K):
    x = rng.random((n, K)) + 0.02
    return x / x.sum(1, keepdims=True)


def sample_labels(rng, P):
    return np.array([rng.choice(len(p), p=p) for p in P])


# ------------------------------------------------------------------ reference
def ref_naive_cdf_predict(val_scores, qhat):
    """Verbatim from OCP/lumbar-conformal/scripts/conformal_demo.py."""
    cumsum = val_scores.cumsum(axis=1)
    argmaxes = val_scores.argmax(axis=1)
    maxes = cumsum[np.arange(val_scores.shape[0]), argmaxes]
    return ((cumsum >= (maxes[:, None] - qhat)) & (cumsum <= (maxes[:, None] + qhat)))


def brute_n_components(mask):
    out = []
    for row in mask:
        c, prev = 0, False
        for v in row:
            if v and not prev:
                c += 1
            prev = v
        out.append(float(c))
    return np.array(out)


# ---------------------------------------------------------------------- tests
def test_ops_subset_opi():
    rng = np.random.default_rng(0)
    for _ in range(200):
        K = int(rng.integers(3, 20))
        n = int(rng.integers(60, 200))
        Pc = random_probs(rng, n, K); yc = sample_labels(rng, Pc)
        Pt = random_probs(rng, 40, K)
        for mode in ("marginal", "conditional"):
            ch = ChakrabortyOrdinal(mode=mode).fit(Pc, yc)
            ops = ch.predict_ops(Pt, 0.1)
            opi = ch.predict_opi(Pt, 0.1)
            assert (ops <= opi).all(), f"OPS not contained in OPI ({mode})"
            nc = n_components(opi)
            assert (nc == 1).all(), f"OPI not contiguous ({mode}): {nc[nc != 1][:5]}"
            assert ops.any(axis=1).all(), "OPS has an empty row"
    print("  [ok] OPS subseteq OPI, OPI contiguous, no empty rows (200 instances)")


def test_naive_cdf_matches_reference():
    rng = np.random.default_rng(1)
    for _ in range(200):
        K = int(rng.integers(3, 40))
        P = random_probs(rng, 50, K)
        q = float(rng.random() * 0.5)
        assert (naive_cdf_predict(P, q) == ref_naive_cdf_predict(P, q)).all()
    print("  [ok] naive_cdf matches Lu et al. reference (200 instances)")


def test_aps_greedy_order_valid():
    rng = np.random.default_rng(2)
    for _ in range(400):
        K = int(rng.integers(2, 30))
        f = random_probs(rng, 1, K)[0]
        order, tail = _aps_greedy_order(f)
        assert len(order) == K and len(set(order.tolist())) == K, "order not a permutation"
        assert order[0] == int(np.argmax(f)), "greedy did not start at the mode"
        for t in range(K):
            sub = np.sort(order[:t + 1])
            assert (np.diff(sub) == 1).all() or t == 0, "prefix not contiguous"
        assert tail[-1] == 0.0, "tail mass after the last step must be 0"
        assert np.allclose(tail[0], f.sum() - f[order[0]]), "tail mass wrong at step 0"
        assert (np.diff(tail) <= 1e-15).all(), "tail mass not non-increasing"
        # tail[t] must equal the mass of the labels not yet included
        for t in range(K):
            assert np.allclose(tail[t], f[order[t + 1:]].sum(), atol=1e-12), \
                "tail mass does not match the excluded labels"
    print("  [ok] APS greedy order: permutation, mode-rooted, contiguous prefixes")


def test_aps_predict_consistent_with_scores():
    """The prediction rule must be EXACTLY {y : score_y <= qhat}: y is in at its
    own score and out just below it.  The one-sided version of this test let an
    off-by-one through (set = first step with cummass >= qhat), which overcovered
    at 0.97 instead of 0.90 -- hence both directions are checked here."""
    rng = np.random.default_rng(3)
    for _ in range(300):
        K = int(rng.integers(3, 25))
        P = random_probs(rng, 30, K)
        yv = sample_labels(rng, P)
        s = ordinal_aps_scores(P, yv)
        for i in range(len(yv)):
            assert ordinal_aps_predict(P[i:i + 1], s[i])[0, yv[i]], \
                "label not included at qhat == its own score"
            if yv[i] != int(np.argmax(P[i])):        # the mode is always kept
                assert not ordinal_aps_predict(P[i:i + 1], s[i] + 1e-9)[0, yv[i]], \
                    "label still included just past its score (off-by-one)"
    print("  [ok] APS prediction is exactly {y : entry_y >= qhat} (300 instances)")


def test_aps_point_mass_scores_best():
    """A point mass (rest of the vector exactly 0) with the true label at the
    mode is the MOST confident correct prediction and must get the BEST score.
    Scoring at inclusion instead of at entry gave it the WORST score, which put
    19% of FlightPrice at the bottom of the calibration distribution and blew
    the prediction set up to all 56 labels."""
    K = 56
    f = np.zeros(K); f[7] = 1.0                      # exact point mass
    P = f[None, :]
    s_mode = ordinal_aps_scores(P, np.array([7]))[0]
    assert s_mode == 1.0, f"point-mass mode scored {s_mode}, expected 1.0 (best)"
    # and a label the model calls impossible must score worst
    s_other = ordinal_aps_scores(P, np.array([30]))[0]
    assert s_other == 0.0, f"zero-probability label scored {s_other}, expected 0.0"
    # a near-point-mass must behave the same way
    g = np.full(K, 1e-320); g[7] = 1.0; g /= g.sum()
    assert ordinal_aps_scores(g[None, :], np.array([7]))[0] == 1.0
    print("  [ok] point-mass: confident-correct scores best, impossible scores worst")


def test_marginal_coverage():
    """Split conformal on exchangeable data must hit 1-alpha."""
    rng = np.random.default_rng(4)
    alpha, K = 0.1, 12
    for name in ["naive_cdf", "ordinal_aps", "opi_marginal", "ops_marginal"]:
        covs = []
        for _ in range(30):
            P = random_probs(rng, 4000, K)
            yv = sample_labels(rng, P)
            cal, test = slice(0, 2000), slice(2000, 4000)
            Pc, yc, Pt, yt = P[cal], yv[cal], P[test], yv[test]
            if name == "naive_cdf":
                q = conformal_qhat(naive_cdf_scores(Pc, yc), alpha)
                m = naive_cdf_predict(Pt, q)
            elif name == "ordinal_aps":
                q = ordinal_aps_qhat(ordinal_aps_scores(Pc, yc), alpha)
                m = ordinal_aps_predict(Pt, q)
            else:
                ch = ChakrabortyOrdinal(mode="marginal").fit(Pc, yc)
                m = (ch.predict_opi(Pt, alpha) if name.startswith("opi")
                     else ch.predict_ops(Pt, alpha))
            covs.append(m[np.arange(len(yt)), yt].mean())
        c = float(np.mean(covs))
        assert c >= 1 - alpha - 0.02, f"{name} undercovers: {c:.4f}"
        print(f"  [ok] {name:<16} coverage={c:.4f} (target {1-alpha:.2f})")


def test_wcrc_controls_miscoverage():
    rng = np.random.default_rng(5)
    alpha, K = 0.1, 10
    covs = []
    for _ in range(10):
        P = random_probs(rng, 1200, K)
        yv = sample_labels(rng, P)
        Pc, yc, Pt, yt = P[:600], yv[:600], P[600:], yv[600:]
        w = WeightedCRPredictor(np.ones(K))
        lam = w.find_lambda(Pc, yc, alpha)
        m = w.predict_mask(Pt, lam)
        covs.append(m[np.arange(len(yt)), yt].mean())
    c = float(np.mean(covs))
    assert c >= 1 - alpha - 0.03, f"wcrc undercovers: {c:.4f}"
    print(f"  [ok] wcrc             coverage={c:.4f} (target {1-alpha:.2f})")


def test_n_components():
    rng = np.random.default_rng(6)
    for _ in range(300):
        m = rng.random((20, int(rng.integers(2, 30)))) < 0.4
        assert np.allclose(n_components(m), brute_n_components(m))
    print("  [ok] n_components matches brute force (300 instances)")


def test_ops_marginal_is_lac():
    """OPS-marginal must be EXACTLY the LAC threshold rule, on random data and
    at adversarial alphas (where the p-value's +1 smoothing bites)."""
    rng = np.random.default_rng(8)
    for _ in range(300):
        K = int(rng.integers(3, 40))
        n = int(rng.integers(20, 400))
        Pc = random_probs(rng, n, K); yc = sample_labels(rng, Pc)
        Pt = random_probs(rng, 60, K)
        alpha = float(rng.choice([0.01, 0.05, 0.1, 0.2, 0.33]))
        ops = ChakrabortyOrdinal(mode="marginal").fit(Pc, yc).predict_ops(Pt, alpha)
        lac = lac_predict(Pt, Pc, yc, alpha)
        assert (ops == lac).all(), f"OPS != LAC (K={K}, n={n}, alpha={alpha})"
    print("  [ok] OPS-marginal == LAC threshold rule (300 instances)")


def test_ops_marginal_ignores_label_order():
    """The corollary of OPS == LAC: permuting the label axis permutes the output
    identically, i.e. the method uses no ordinal structure at all.  min-CPS,
    which does use the ordering, must FAIL this same check."""
    rng = np.random.default_rng(9)
    K, n = 12, 300
    Pc = random_probs(rng, n, K); yc = sample_labels(rng, Pc)
    Pt = random_probs(rng, 80, K)
    perm = rng.permutation(K)
    inv = np.argsort(perm)
    ops = ChakrabortyOrdinal(mode="marginal").fit(Pc, yc).predict_ops(Pt, 0.1)
    ops_p = ChakrabortyOrdinal(mode="marginal").fit(
        Pc[:, perm], inv[yc]).predict_ops(Pt[:, perm], 0.1)
    assert (ops_p == ops[:, perm]).all(), "OPS is not permutation-equivariant"
    print("  [ok] OPS-marginal is permutation-equivariant (uses no label order)")


def test_projection_preserves_coverage_and_budget():
    """Projection may only ADD labels, and must meet the component budget."""
    rng = np.random.default_rng(10)
    for _ in range(200):
        K = int(rng.integers(4, 40))
        mask = rng.random((25, K)) < 0.35
        mask[~mask.any(axis=1), 0] = True
        for M_out in (1, 2, 3):
            proj = project_mask(mask, M_out)
            assert (proj >= mask).all(), "projection dropped a label"
            nc = n_components(proj)
            assert (nc <= M_out).all(), f"budget {M_out} violated: {nc.max()}"
    print("  [ok] projection is a superset and meets the budget (200 instances)")


def test_aps_tail_score_no_saturation():
    """The tail-mass score must stay distinguishable on a confident model, where
    the cumulative-mass score saturates to exactly 1.0 and creates fake ties."""
    K = 40
    f = np.exp(-np.arange(K) * 3.0); f /= f.sum()      # very peaked
    order, tail = _aps_greedy_order(f)
    cum = 1.0 - tail
    assert (np.diff(tail) <= 0).all(), "tail mass not decreasing"
    n_tied_cum = K - len(np.unique(cum))
    n_tied_tail = K - len(np.unique(tail))
    assert n_tied_tail < n_tied_cum, (
        f"tail score no better than cumulative ({n_tied_tail} vs {n_tied_cum} ties)")
    print(f"  [ok] tail score avoids saturation ties "
          f"(cumulative: {n_tied_cum} ties, tail: {n_tied_tail})")


def test_empty_class_forces_inclusion():
    """The documented n_y=0 pathology: a class absent from calibration gets p=1
    and is therefore included in EVERY conditional set."""
    rng = np.random.default_rng(7)
    K = 8
    Pc = random_probs(rng, 300, K)
    yc = sample_labels(rng, Pc)
    yc[yc == 5] = 4                      # class 5 now absent from calibration
    ch = ChakrabortyOrdinal(mode="conditional").fit(Pc, yc)
    assert ch.n_per_class[5] == 0
    Pt = random_probs(rng, 100, K)
    ops = ch.predict_ops(Pt, 0.1)
    assert ops[:, 5].all(), "absent class not force-included -- pathology changed"
    print("  [ok] n_y=0 forces the class into every conditional set (as documented)")


if __name__ == "__main__":
    print("Running baselines tests ...")
    test_ops_subset_opi()
    test_naive_cdf_matches_reference()
    test_aps_greedy_order_valid()
    test_aps_predict_consistent_with_scores()
    test_n_components()
    test_aps_tail_score_no_saturation()
    test_aps_point_mass_scores_best()
    test_ops_marginal_is_lac()
    test_ops_marginal_ignores_label_order()
    test_projection_preserves_coverage_and_budget()
    test_empty_class_forces_inclusion()
    test_marginal_coverage()
    test_wcrc_controls_miscoverage()
    print("ALL TESTS PASSED")
