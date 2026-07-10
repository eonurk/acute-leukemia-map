"""Emit the reproducible stability-selected panel + validate it under LOCO.

Deliverable:
  1. results/stable_panel.json  -- genes with selection frequency >= threshold
     (fit on ALL data; the list you would put in a methods section).
  2. LOCO check: does the stability-selection pipeline cost accuracy vs one mRMR run?
     (selection redone inside each training fold -> no leakage.)
"""
from __future__ import annotations
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import balanced_accuracy_score, accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, quantize as Q, featsel as S, validate as V
import stability as ST

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
B, NLEV = 2, 4
PI_THR = 0.6          # deployment threshold on selection frequency
K_FINAL = 20          # matched panel size for the LOCO comparison
N_BOOT_FULL = 60
N_BOOT_FOLD = 25


def eval_panel(X, y, cohort, cols_fn):
    ba, pa = [], []
    for c in np.unique(cohort):
        tr = np.where(cohort != c)[0]; te = np.where(cohort == c)[0]
        cols = cols_fn(X[tr], y[tr])
        q = Q.QuantileQuantizer(B).fit(X[tr])
        Qtr, Qte = q.transform(X[tr])[:, cols], q.transform(X[te])[:, cols]
        pred = V.fit_predict_panel(Qtr, y[tr], Qte, NLEV)
        ba.append(balanced_accuracy_score(y[te], pred)); pa.append(accuracy_score(y[te], pred))
    return float(np.mean(ba)), float(np.mean(pa))


def main():
    d = D.load_dataset("corrected", "WHO_2022")
    X, y, cohort, genes = d["X"], LabelEncoder().fit_transform(d["y"]), d["cohort"], d["genes"]

    # ---------- 1) deployment panel: stability selection on ALL data ----------
    print(f"stability selection on all data ({N_BOOT_FULL} stratified 50% subsamples)...")
    pi = ST.selection_frequency(X, y, b=B, k_run=30, n_boot=N_BOOT_FULL)
    order = np.argsort(pi)[::-1]
    print("selection-frequency threshold sweep:")
    for t in [0.4, 0.5, 0.6, 0.8, 1.0]:
        print(f"  pi >= {t:.1f} : {(pi >= t).sum():3d} genes")
    keep = order[pi[order] >= PI_THR]
    panel = [dict(rank=i + 1, ensembl=str(genes[g]).split(".")[0],
                  selection_freq=round(float(pi[g]), 3)) for i, g in enumerate(keep)]
    print(f"\nDEPLOYMENT PANEL (pi >= {PI_THR}): {len(panel)} genes")

    # ---------- 2) LOCO validation of the stability-selection pipeline ----------
    print(f"\nLOCO comparison at {K_FINAL} genes (selection redone per fold)...")

    def cols_single_mrmr(Xtr, ytr):
        Qtr = Q.QuantileQuantizer(B).fit_transform(Xtr)
        o, _ = S.mrmr_order(Qtr, ytr, NLEV, n_select=K_FINAL, pool_size=600)
        return o[:K_FINAL]

    def cols_stability(Xtr, ytr):
        pif = ST.selection_frequency(Xtr, ytr, b=B, k_run=30, n_boot=N_BOOT_FOLD)
        return np.argsort(pif)[::-1][:K_FINAL]

    ba_s, pa_s = eval_panel(X, y, cohort, cols_single_mrmr)
    ba_st, pa_st = eval_panel(X, y, cohort, cols_stability)
    print(f"  single-run mRMR   : balanced={ba_s:.3f}  plain={pa_s:.3f}")
    print(f"  stability-selected: balanced={ba_st:.3f}  plain={pa_st:.3f}")

    out = dict(pi_threshold=PI_THR, n_boot_full=N_BOOT_FULL, panel_size=len(panel),
               panel=panel,
               loco=dict(k_final=K_FINAL,
                         single_mrmr=dict(balanced=ba_s, plain=pa_s),
                         stability=dict(balanced=ba_st, plain=pa_st)),
               freq_sweep={str(t): int((pi >= t).sum()) for t in [0.4,0.5,0.6,0.8,1.0]})
    json.dump(out, open(os.path.join(RESULTS, "stable_panel.json"), "w"), indent=2)
    # also dump full pi for the figure
    np.save(os.path.join(RESULTS, "stable_pi.npy"),
            np.array([(str(genes[g]).split(".")[0], pi[g]) for g in order[:40]], dtype=object))
    print(f"\nsaved results/stable_panel.json ({len(panel)} genes)")
    print("BASE_IDS=" + ",".join(p["ensembl"] for p in panel))


if __name__ == "__main__":
    main()
