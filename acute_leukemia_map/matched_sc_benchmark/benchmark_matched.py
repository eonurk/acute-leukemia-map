"""Score the 3 bulk deconvolution methods against the matched single-cell census.

Ground truth  : sc_composition.csv  (per-specimen cell-fraction over 35 states, sc_composition.py)
Predictions   : nnls / bayesprism(InstaPrism) / music _composition.csv from deconv_method_comparison/
Anchor        : flow blast% from RNA-seq/AML/meta.csv (independent, per-sample)

For each method we report, vs the sc census, per-sample and per-state agreement
(Pearson, Lin's CCC, RMSE, cosine, Aitchison, Jensen-Shannon), plus a flow-blast% check on
the residual-lymphocyte mass. This is the first NON-circular, matched-composition test of
these methods on this cohort -- the sc census is measured, not reconstructed from the same
reference-fit the bulk methods optimise.

Writes  benchmark_matched_{persample,perstate,summary,coarse_*}.csv
        and benchmark_matched.png
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd
from scipy.spatial.distance import jensenshannon

HERE = os.path.dirname(os.path.abspath(__file__))
MAP = os.path.dirname(HERE)
ROOT = os.path.dirname(MAP)
sys.path.insert(0, os.path.join(ROOT, "src"))
import annotations as A                                        # noqa: E402

STATES = list(A.CELL_STATE_ORDER)
# thymic T-development states: the reference has them (for T-ALL), but they CANNOT occur in
# an AML bone-marrow/PB sample. Any bulk mass here is the thymus-reference batch bleed the
# map's panel-B z-score removes. We report agreement both including and excluding them, since
# excluding impossible states is the fair per-sample comparison against the sc census.
IMPOSSIBLE = ["DP-T", "DN-T", "ETP-T"]
POSSIBLE = [s for s in STATES if s not in IMPOSSIBLE]
METHODS = {"NNLS": "nnls_composition.csv",
           "InstaPrism": "bayesprism_composition.csv",
           "MuSiC": "music_composition.csv"}
CMP = os.path.join(MAP, "deconv_method_comparison")

LINEAGE = {}
for s in ["HSC", "MPP-MyLy", "MPP-MkEry", "LMPP", "MLP", "CLP", "Cycling-Prog"]:
    LINEAGE[s] = ("primitive", "#3b6fb0")
for s in ["GMP", "GMP-Mono", "GMP-Neut", "ProMono", "Mono", "cDC", "pDC", "EoBasoMast"]:
    LINEAGE[s] = ("myeloid", "#e0872a")
for s in ["Early-Ery", "Late-Ery", "MEP", "Mega"]:
    LINEAGE[s] = ("ery/mega", "#c0504d")
for s in ["Pre-ProB", "Pro-B", "Pre-B", "Immature-B", "Mature-B", "Plasma"]:
    LINEAGE[s] = ("B", "#6aa84f")
for s in ["CD4-Mem", "CD4-Naive", "CD8-Mem", "CD8-Naive", "Treg", "NK", "NK-CD56hi",
          "DN-T", "DP-T", "ETP-T"]:
    LINEAGE[s] = ("T/NK", "#8e7cc3")
LYMPHOID = [s for s, (g, _) in LINEAGE.items() if g in ("B", "T/NK")]
COARSE_ORDER = ["primitive", "myeloid", "ery/mega", "B", "T/NK"]


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx, vy = x.var(), y.var()
    cov = ((x - x.mean()) * (y - y.mean())).mean()
    d = vx + vy + (x.mean() - y.mean()) ** 2
    return 2 * cov / d if d > 0 else np.nan


def clr(v, eps=1e-4):
    v = np.asarray(v, float) + eps
    return np.log(v) - np.log(v).mean()


def pair_metrics(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
    cos = x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)
    return dict(pearson=r, ccc=ccc(x, y), rmse=float(np.sqrt(((x - y) ** 2).mean())),
                cosine=float(cos), aitchison=float(np.linalg.norm(clr(x) - clr(y))),
                jsd=float(jensenshannon(x + 1e-12, y + 1e-12) ** 2))


def coarse_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for group in COARSE_ORDER:
        members = [s for s in cols if LINEAGE[s][0] == group]
        out[group] = df[members].sum(1) if members else 0.0
    return out.div(out.sum(1), axis=0).fillna(0.0)


def load_method(fname):
    df = pd.read_csv(os.path.join(CMP, fname), index_col=0)
    have = [s for s in STATES if s in df.columns]
    if len(have) < len(STATES):
        print(f"  ! {fname}: only {len(have)}/{len(STATES)} state columns matched")
    return df[have].reindex(columns=STATES).fillna(0.0)


def main():
    truth = pd.read_csv(os.path.join(HERE, "sc_composition.csv"), index_col=0)[STATES]
    ids = list(truth.index)
    print(f"matched specimens: {len(ids)}")

    meta = pd.read_csv(os.path.join(ROOT, "RNA-seq", "AML", "meta.csv"))
    meta["xid"] = "X" + meta["sample_id"].astype(str).str.replace("^X", "", regex=True)
    blast = pd.to_numeric(meta.set_index("xid")["blasts"], errors="coerce")

    preds = {m: load_method(f) for m, f in METHODS.items()}
    for m, p in preds.items():
        miss = [i for i in ids if i not in p.index]
        if miss:
            print(f"  ! {m}: missing {len(miss)} ids: {miss}")

    # ---- per-sample metrics, both including all 35 states and excluding impossible ones ----
    rows = []
    for m, p in preds.items():
        for scope, cols in [("all35", STATES), ("no_thymic", POSSIBLE)]:
            P = p.reindex(ids)[cols].fillna(0.0); P = P.div(P.sum(1), axis=0)
            T = truth[cols].div(truth[cols].sum(1), axis=0)
            for i in ids:
                rows.append(dict(sample=i, method=m, scope=scope,
                                 **pair_metrics(T.loc[i].values, P.loc[i].values)))
    persample = pd.DataFrame(rows)
    persample.to_csv(os.path.join(HERE, "benchmark_matched_persample.csv"), index=False)

    prows = []
    for m, p in preds.items():
        P = p.reindex(ids).fillna(0.0); P = P.div(P.sum(1), axis=0)
        for s in STATES:
            x, y = truth[s].values, P[s].values
            prows.append(dict(state=s, method=m, lineage=LINEAGE[s][0],
                              pearson=(np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan),
                              ccc=ccc(x, y), rmse=float(np.sqrt(((x - y) ** 2).mean())),
                              truth_mean=float(x.mean()), pred_mean=float(y.mean())))
    perstate = pd.DataFrame(prows)
    perstate.to_csv(os.path.join(HERE, "benchmark_matched_perstate.csv"), index=False)

    # ---- summaries (both scopes) + flow anchor ----
    metric_cols = ["pearson", "ccc", "rmse", "cosine", "aitchison", "jsd"]
    summ = {sc: persample[persample.scope == sc].groupby("method")[metric_cols].mean().reindex(METHODS)
            for sc in ["all35", "no_thymic"]}
    bl = blast.reindex(ids)
    anchor = {"sc_truth": np.corrcoef(truth[LYMPHOID].sum(1), 100 - bl)[0, 1]}
    for m, p in preds.items():
        P = p.reindex(ids).fillna(0.0); P = P.div(P.sum(1), axis=0)
        anchor[m] = np.corrcoef(P[LYMPHOID].sum(1), 100 - bl)[0, 1]
    summ["all35"]["lymph_vs_blast_r"] = pd.Series({m: anchor[m] for m in METHODS})
    summ["all35"].to_csv(os.path.join(HERE, "benchmark_matched_summary.csv"))
    summ["no_thymic"].to_csv(os.path.join(HERE, "benchmark_matched_summary_nothymic.csv"))
    summ["no_thymic"].to_csv(os.path.join(HERE, "benchmark_matched_primary_summary.csv"))

    coarse_rows = []
    for m, p in preds.items():
        for scope, cols in [("all35", STATES), ("no_thymic", POSSIBLE)]:
            T = coarse_table(truth[cols], cols)
            P = coarse_table(p.reindex(ids)[cols].fillna(0.0), cols)
            for i in ids:
                coarse_rows.append(dict(sample=i, method=m, scope=scope,
                                        **pair_metrics(T.loc[i].values, P.loc[i].values)))
    coarse = pd.DataFrame(coarse_rows)
    coarse.to_csv(os.path.join(HERE, "benchmark_matched_coarse_persample.csv"), index=False)
    coarse_summary = {
        sc: coarse[coarse.scope == sc].groupby("method")[metric_cols].mean().reindex(METHODS)
        for sc in ["all35", "no_thymic"]
    }
    coarse_summary["all35"].to_csv(os.path.join(HERE, "benchmark_matched_coarse_summary.csv"))
    coarse_summary["no_thymic"].to_csv(os.path.join(HERE, "benchmark_matched_coarse_summary_nothymic.csv"))
    coarse_summary["no_thymic"].to_csv(os.path.join(HERE, "benchmark_matched_coarse_primary_summary.csv"))

    for sc in ["no_thymic", "all35"]:
        print(f"\n=== mean agreement vs single-cell census — {sc} (n={len(ids)}) ===")
        print(summ[sc].round(3).to_string())
    for sc in ["no_thymic", "all35"]:
        print(f"\n=== COARSE lineage agreement vs single-cell census — {sc} (n={len(ids)}) ===")
        print(coarse_summary[sc].round(3).to_string())
    print(f"\nflow anchor: corr(lymphoid fraction, 100 - blast%)   sc_truth={anchor['sc_truth']:.3f}  "
          + "  ".join(f"{m}={anchor[m]:.3f}" for m in METHODS))

    make_figure(truth, preds, persample, perstate, ids, bl, anchor,
                summ["no_thymic"]["ccc"].to_dict())
    make_coarse_figure(truth, preds, ids, coarse_summary["no_thymic"]["ccc"].to_dict())
    print("\nsaved benchmark_matched_{persample,perstate,summary}.csv + benchmark_matched.png")


def make_figure(truth, preds, persample, perstate, ids, bl, anchor, ccc_nt):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])

    # row 1: pooled scatter per method
    for k, (m, p) in enumerate(preds.items()):
        ax = fig.add_subplot(gs[0, k])
        P = p.reindex(ids).fillna(0.0); P = P.div(P.sum(1), axis=0)
        for s in STATES:
            ax.scatter(truth[s].values, P[s].values, s=16, alpha=.6,
                       color=LINEAGE[s][1], edgecolors="none")
        lim = max(truth.values.max(), P.values.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=.8, alpha=.5)
        sm = persample[(persample.method == m) & (persample.scope == "all35")]
        ax.set_title(f"{m}\nCCC={sm.ccc.mean():.2f} (no-thymic {ccc_nt[m]:.2f})  "
                     f"r={sm.pearson.mean():.2f}  RMSE={sm.rmse.mean():.3f}", fontsize=11)
        ax.set_xlabel("single-cell census (truth)"); ax.set_ylabel("bulk deconvolution")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    handles = [plt.Line2D([0], [0], marker="o", ls="", color=c, label=g)
               for g, c in {v[0]: v[1] for v in LINEAGE.values()}.items()]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 1.0))

    # row 2a: per-state CCC (mean over methods) ordered
    ax = fig.add_subplot(gs[1, :2])
    piv = perstate.pivot(index="state", columns="method", values="ccc").reindex(STATES)
    order = piv.mean(1).sort_values().index
    piv = piv.reindex(order)
    x = np.arange(len(order)); w = 0.26
    for j, m in enumerate(METHODS):
        ax.bar(x + (j - 1) * w, piv[m].values, w, label=m,
               color=["#3b6fb0", "#e0872a", "#8e7cc3"][j])
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=90, fontsize=7)
    ax.axhline(0, color="k", lw=.6)
    ax.set_ylabel("per-state CCC (across specimens)"); ax.legend(fontsize=9, frameon=False)
    ax.set_title("Which cell states each method recovers", fontsize=11)

    # row 2b: flow anchor
    ax = fig.add_subplot(gs[1, 2])
    ax.scatter(100 - bl.values, truth[LYMPHOID].sum(1).values, s=40, color="k",
               label=f"sc truth (r={anchor['sc_truth']:.2f})", zorder=3)
    for j, (m, p) in enumerate(preds.items()):
        P = p.reindex(ids).fillna(0.0); P = P.div(P.sum(1), axis=0)
        ax.scatter(100 - bl.values, P[LYMPHOID].sum(1).values, s=28, alpha=.7,
                   color=["#3b6fb0", "#e0872a", "#8e7cc3"][j],
                   label=f"{m} (r={anchor[m]:.2f})")
    ax.set_xlabel("100 - flow blast%  (normal fraction)")
    ax.set_ylabel("lymphoid fraction"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Flow anchor (orthogonal)", fontsize=11)

    fig.suptitle("Matched bulk-vs-single-cell deconvolution benchmark — 16 Leucegene specimens "
                 "(GSE241989 scRNA ↔ AMLmap bulk)", fontsize=13, y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "benchmark_matched.png"), dpi=140, bbox_inches="tight")


def make_coarse_figure(truth, preds, ids, ccc_nt):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = coarse_table(truth[POSSIBLE], POSSIBLE)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    colors = {"primitive": "#3b6fb0", "myeloid": "#e0872a", "ery/mega": "#c0504d",
              "B": "#6aa84f", "T/NK": "#8e7cc3"}
    for ax, (m, p) in zip(axes, preds.items()):
        P = coarse_table(p.reindex(ids)[POSSIBLE].fillna(0.0), POSSIBLE)
        for group in COARSE_ORDER:
            ax.scatter(T[group], P[group], s=36, alpha=.75, color=colors[group],
                       edgecolors="none", label=group)
        lim = max(float(T.max().max()), float(P.max().max())) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=.8, alpha=.5)
        ax.set_title(f"{m}\ncoarse no-thymic CCC={ccc_nt[m]:.2f}", fontsize=11)
        ax.set_xlabel("single-cell lineage fraction")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    axes[0].set_ylabel("bulk deconvolution lineage fraction")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Matched bulk-vs-single-cell coarse lineage benchmark — no thymic AML states",
                 fontsize=13, y=1.08)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "benchmark_matched_coarse.png"), dpi=140,
                bbox_inches="tight")


if __name__ == "__main__":
    main()
