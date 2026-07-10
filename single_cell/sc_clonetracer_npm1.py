"""CloneTracer (NPM1-dominated) — the CLEAN, batch-free single-cell proof.

Leukemic status here is GENOTYPE (CloneTracer clonal assignment), and leukemic + healthy
cells come from the SAME samples, so donor/study batch cancels (unlike a cross-donor atlas).
We show the cells directly:
  * embedding of 62,394 cells, colored by cell type and by genotype status
  * within-cell-type leukemic-vs-healthy AUC (patient-split) — real in blasts, ~chance in
    lymphoid bystanders (NK/B), the built-in negative control
  * the named program: genes separating leukemic from healthy MONOCYTES (the clean stratum)

Scope (honest): this is CONCEPT proof that a leukemic cell carries a cell-intrinsic program
vs a healthy cell of the same type. The cohort is NPM1-dominated, so it is not a per-driver
validation of STAG2/BCOR/SRSF2 (those remain bulk-level claims).

Outputs single_cell/results/sc_clonetracer.png + .json
"""
from __future__ import annotations
import os, json, warnings
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from paths import CLONETRACER  # noqa: E402
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scipy.io
from sklearn.decomposition import TruncatedSVD
from scipy.stats import mannwhitneyu

SC = str(CLONETRACER)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT, exist_ok=True)


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); r = np.empty(n)
    r[o] = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    return np.clip(r, 0, 1)


def main():
    X = scipy.io.mmread(os.path.join(SC, "sc_expr.mtx")).tocsr().T.tocsr()   # cells x genes
    genes = np.array([l.strip() for l in open(os.path.join(SC, "sc_genes.txt"))])
    meta = pd.read_csv(os.path.join(SC, "sc_meta.csv"), index_col=0)
    status = (meta["status"].values == "leukemic").astype(int)
    ct = meta["ct_simple"].values
    print(f"cells={X.shape[0]} genes={X.shape[1]} leukemic={status.sum()} healthy={(status==0).sum()}")

    # embedding: SVD(30) on log-normalized HVG -> UMAP 2D
    import umap
    svd = TruncatedSVD(n_components=30, random_state=0).fit_transform(X)
    emb = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=0).fit_transform(svd)
    coords = pd.DataFrame(dict(x=emb[:, 0], y=emb[:, 1], celltype=ct, leukemic=status,
                               patient=meta["patient"].values))
    coords.to_csv(os.path.join(OUT, "sc_embedding.csv"), index=False)
    print("embedded ->", os.path.join(OUT, "sc_embedding.csv"))

    # monocyte program: leukemic vs healthy WITHIN each patient, then aggregate.
    # (Pooling across patients confounds with patient sex/batch -> XIST etc. Within-patient
    #  pairing cancels it: same patient = same sex/background.)
    from scipy import stats
    m = ct == "Monocytes"
    Xm = X[m].toarray(); ym = status[m]; pm = meta["patient"].values[m]
    per_patient = []
    contrib = []
    for pt in np.unique(pm):
        sel = pm == pt
        lk, hl = Xm[sel & (ym == 1)], Xm[sel & (ym == 0)]
        if len(lk) >= 20 and len(hl) >= 20:            # both classes present in this patient
            per_patient.append(lk.mean(0) - hl.mean(0))
            contrib.append(pt)
    D = np.vstack(per_patient)                          # patients x genes, within-patient LFC
    lfc = D.mean(0)
    t, p = stats.ttest_1samp(D, 0.0, axis=0)            # consistent across patients?
    q = bh(np.where(np.isfinite(p), p, 1.0))
    sig = q < 0.05
    up = [(genes[i], round(float(lfc[i]), 2)) for i in np.argsort(-lfc) if sig[i]][:12]
    dn = [(genes[i], round(float(lfc[i]), 2)) for i in np.argsort(lfc) if sig[i]][:12]
    print(f"monocyte program ({len(contrib)} patients, within-patient): "
          f"{int(sig.sum())} genes FDR<.05 | up: {[g for g,_ in up[:6]]}")

    # AUC per cell type (reuse the genotype-defined, patient-split result)
    scj = json.load(open(os.path.join(RESULTS, "sc_cellintrinsic.json")))

    out = dict(n_cells=int(X.shape[0]), n_leukemic=int(status.sum()), n_healthy=int((status == 0).sum()),
               monocyte_program_size=int(sig.sum()), monocyte_program_patients=len(contrib),
               monocyte_up=[g for g, _ in up], monocyte_down=[g for g, _ in dn],
               within_celltype_auc=scj["within_celltype"], unconditioned_auc=scj["unconditioned_auc"])
    json.dump(out, open(os.path.join(OUT, "sc_clonetracer.json"), "w"), indent=2)
    make_figure(coords, out, up)
    print("saved single_cell/results/sc_clonetracer.json")


def make_figure(coords, out, up):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    AMBER, SLATE = "#e0872a", "#5d6b80"
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])

    # A: UMAP by cell type
    axA = fig.add_subplot(gs[0, 0])
    cts = sorted(coords["celltype"].unique())
    cmap = plt.cm.tab10(np.linspace(0, 1, len(cts)))
    for c, col in zip(cts, cmap):
        s = coords[coords["celltype"] == c]
        axA.scatter(s["x"], s["y"], s=1.2, color=col, alpha=.5, linewidths=0, rasterized=True)
        axA.scatter([], [], s=22, color=col, label=c)
    axA.legend(loc="upper left", fontsize=7.5, markerscale=1, frameon=False, ncol=1)
    axA.set_title("62,394 cells by projected cell type", fontsize=11)
    axA.set_xticks([]); axA.set_yticks([])

    # B: UMAP by genotype status
    axB = fig.add_subplot(gs[0, 1])
    for lab, v, col in [("healthy (genotype WT)", 0, SLATE), ("leukemic (genotype)", 1, AMBER)]:
        s = coords[coords["leukemic"] == v]
        axB.scatter(s["x"], s["y"], s=1.2, color=col, alpha=.45, linewidths=0, rasterized=True, label=lab)
    lg = axB.legend(loc="upper left", fontsize=9, markerscale=8, frameon=False)
    axB.set_title("same cells by CloneTracer genotype\nleukemic & healthy overlap in myeloid — separation is WITHIN type",
                  fontsize=11)
    axB.set_xticks([]); axB.set_yticks([])

    # C: within-cell-type AUC (leukemic-vs-healthy detectable within a fixed type) — full width
    axC = fig.add_subplot(gs[1, :])
    rows = [(c, v) for c, v in out["within_celltype_auc"].items() if v["auc"] is not None]
    rows.sort(key=lambda r: r[1]["auc"])
    LYMPH = {"NK cells", "B cells", "T cells"}
    y = np.arange(len(rows))
    cols = [SLATE if c in LYMPH else AMBER for c, _ in rows]
    axC.barh(y, [v["auc"] - 0.5 for _, v in rows], left=0.5, color=cols, alpha=.9)
    for yi, (c, v) in zip(y, rows):
        tag = "   ● lymphoid control" if c in LYMPH else ""
        axC.text(v["auc"] + .004, yi, f"{v['auc']:.2f}  ({v['healthy']}h/{v['leukemic']}l, {v['n_pat']}pt){tag}",
                 va="center", fontsize=8)
    axC.axvline(0.5, color="#444", lw=1.2)
    axC.set_yticks(y); axC.set_yticklabels([c for c, _ in rows], fontsize=9)
    axC.set_xlim(0.5, 1.02)
    axC.set_xlabel("within-cell-type leukemic-vs-healthy AUC  (held-out by patient, genotype-defined)")
    axC.set_title("The clean quantification: leukemic status is detectable WITHIN a fixed cell type — "
                  "strongest in blasts,\nfading as cells mature, and at chance in lymphoid bystanders "
                  "(the built-in control that rules out batch)", fontsize=10.5, loc="left")
    axC.grid(axis="x", alpha=.25)

    fig.suptitle("A leukemic cell carries a cell-intrinsic program — shown cell by cell "
                 "(CloneTracer, genotype-defined, batch-free)", fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sc_clonetracer.png"), dpi=140, bbox_inches="tight")
    print("wrote single_cell/results/sc_clonetracer.png")


if __name__ == "__main__":
    main()
