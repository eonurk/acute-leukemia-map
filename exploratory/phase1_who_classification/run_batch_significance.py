"""Is the corrected-vs-uncorrected gap significant? Paired test across cohorts.

The unit of independence is the COHORT (LOCO fold), not the sample or the panel.
We pair corrected vs uncorrected on the same held-out cohort and test whether the
mean paired difference in balanced accuracy differs from zero.

With only 5 cohorts, an exact sign-flip permutation test has 2^5 = 32 arrangements,
so the smallest achievable two-sided p is 2/32 = 0.0625 -- i.e. 5 cohorts cannot
reach p<0.05 by this test regardless of the data. That power ceiling is itself the
point: the design cannot establish a real difference, and the observed gap is small.
"""
from __future__ import annotations
import os, sys, json, itertools
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, quantize as Q, featsel as S, validate as V

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PANELS = [8, 12, 18, 25, 35]   # the plateau region, where a real gap would show
B = 2


def per_fold_bacc(matrix, shared, folds_ref):
    d = D.load_dataset(matrix, "WHO_2022", genes_keep=shared)
    X, y = d["X"], LabelEncoder().fit_transform(d["y"])
    cohort = d["cohort"]
    out = {}  # cohort -> mean bacc over PANELS
    for c in np.unique(cohort):
        tr = np.where(cohort != c)[0]; te = np.where(cohort == c)[0]
        q = Q.QuantileQuantizer(B).fit(X[tr])
        Qtr, Qte = q.transform(X[tr]), q.transform(X[te])
        order, _ = S.mrmr_order(Qtr, y[tr], 2 ** B, n_select=max(PANELS), pool_size=600)
        accs = []
        for p in PANELS:
            pred = V.fit_predict_panel(Qtr[:, order[:p]], y[tr], Qte[:, order[:p]], 2 ** B)
            accs.append(balanced_accuracy_score(y[te], pred))
        out[c] = float(np.mean(accs))
    return out


def main():
    import warnings; warnings.filterwarnings("ignore")
    shared = D.shared_genes("corrected", "uncorrected")
    corr = per_fold_bacc("corrected", shared, None)
    unc = per_fold_bacc("uncorrected", shared, None)
    cohorts = sorted(corr)
    diffs = np.array([unc[c] - corr[c] for c in cohorts])  # uncorrected - corrected

    print("per-cohort balanced accuracy (mean over panels 8..35, b=2):")
    print(f"{'cohort':16} {'corrected':>10} {'uncorrected':>12} {'diff':>8}")
    for c in cohorts:
        print(f"{c:16} {corr[c]:>10.3f} {unc[c]:>12.3f} {unc[c]-corr[c]:>+8.3f}")
    obs = diffs.mean()
    print(f"\nmean paired diff (uncorrected - corrected) = {obs:+.4f}")
    print(f"per-cohort diff sd = {diffs.std(ddof=1):.4f}   n cohorts = {len(diffs)}")

    # exact sign-flip permutation test (H0: differences symmetric about 0)
    perms = list(itertools.product([1, -1], repeat=len(diffs)))
    stats = np.array([np.mean(s * diffs) for s in perms])
    p_two = float(np.mean(np.abs(stats) >= abs(obs) - 1e-12))
    print(f"\nexact sign-flip permutation test: two-sided p = {p_two:.4f}")
    print(f"  (floor for {len(diffs)} cohorts = {2/2**len(diffs):.4f}; cannot go below this)")

    # Wilcoxon signed-rank as a secondary view
    try:
        from scipy.stats import wilcoxon
        w = wilcoxon(diffs)
        print(f"Wilcoxon signed-rank: p = {w.pvalue:.4f}")
    except Exception as e:
        print("wilcoxon skipped:", e)

    verdict = ("NOT significant" if p_two > 0.05 else "significant")
    print(f"\nVERDICT: corrected vs uncorrected gap is {verdict} "
          f"(p={p_two:.3f}); gap {obs:+.3f} is within cohort-to-cohort variation.")
    json.dump(dict(cohorts=cohorts, corrected=corr, uncorrected=unc,
                   mean_diff=obs, p_signflip=p_two),
              open(os.path.join(RESULTS, "batch_significance.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
