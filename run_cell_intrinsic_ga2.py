"""Cell-intrinsic vs compositional, using the BEST deconvolution method's composition.

This repeats run_cell_intrinsic.py but replaces the coarse van-Galen 9-score
composition axis with the Cordes-native Global Annotations 2 (GA2) deconvolution
from the winning method (InstaPrism/BayesPrism -- see
acute_leukemia_map/cordes_native_benchmark/benchmark_cordes_native_allmethods.csv,
best on the matched no-thymic AML control).

For each lesion, LOCO by cohort, three detectors on held-out cohorts:
  comp  : GA2 cell-state fractions (21 no-thymic states) + blast%  -> the mixture
  expr  : 2-bit CMIM gene panel (identical to run_cell_intrinsic)  -> the bulk signature
  both  : composition + expression                                 -> does expression ADD?

  cell-intrinsic gain     = AUC(both) - AUC(comp)
  compositional fraction  = (AUC_comp-0.5) / (AUC_both-0.5)
  cell-intrinsic fraction = 1 - compositional fraction

Because the expression panel is selected the same way, `expr` is identical to the
van-Galen run; only the composition block changes. So the head-to-head answers:
does a *better, ontology-native* composition estimate absorb signal the van-Galen
scores called cell-intrinsic?  results/cell_intrinsic_ga2_compare.* holds the diff.
"""
from __future__ import annotations
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import lesions as L  # noqa: E402
import data as D, mi_select as MIS, validate as V  # noqa: E402
import natfig as NF  # noqa: E402
from run_diagnostic_budget import build_targets, prefilter_quantize  # noqa: E402
from run_cell_intrinsic import logit_auc  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
NLEV, PANEL = 4, 15
BEST_METHOD = "InstaPrism"
GA2_COMP = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "acute_leukemia_map", "cordes_native_benchmark",
                        "method_comparison", "bayesprism_composition.csv")
# thymic states are biologically impossible in AML marrow/PB -> the AML control
THYMIC = ["DN1", "DN2", "DN3", "ISP", "DP_CD3min", "DP_CD3plus"]
GA2_STATES = ["BMT", "CD4", "CD8", "cDC", "ClassicalMono", "CLP", "CMP", "DN1", "DN2",
              "DN3", "DP_CD3min", "DP_CD3plus", "EoBasoMast", "Erythroid", "HSC",
              "ImmatureB", "ISP", "LMPP", "MatureB", "MKP", "MPP", "NK",
              "NonClassicalMono", "pDC", "Plasma", "PreB", "ProB"]
NO_THYMIC = [s for s in GA2_STATES if s not in THYMIC]


def load_ga2_composition(samples):
    """GA2 no-thymic fractions (re-normalized) + blast%, aligned to `samples`."""
    ga2 = pd.read_csv(GA2_COMP, index_col=0).reindex(samples)
    frac = ga2[NO_THYMIC].astype(float)
    frac = frac.div(frac.sum(1).replace(0, np.nan), axis=0).fillna(0.0)  # re-norm over no-thymic
    meta = pd.read_csv(os.path.join(L.AML, "meta.csv")).set_index("sample_id").reindex(samples)
    blast = pd.to_numeric(meta["blasts"], errors="coerce").to_numpy()
    COMP = np.column_stack([frac.to_numpy(), blast])  # +blast% (NaN imputed per fold)
    return COMP, NO_THYMIC + ["blast%"]


def main():
    t0 = time.time()
    X, genes, samples = D.load_counts("uncorrected")
    Xlog = np.log1p(X)
    labels = L.load_labels().set_index("sample_id").reindex(samples).reset_index()
    cohort = labels["cohort"].to_numpy()

    COMP, comp_names = load_ga2_composition(samples)
    print(f"GA2 composition ({BEST_METHOD}): {COMP.shape[1]} features "
          f"({len(NO_THYMIC)} no-thymic states + blast%)")

    targets = build_targets(labels)
    folds = [(np.where(cohort != c)[0], np.where(cohort == c)[0]) for c in np.unique(cohort)]
    cache = [(tr, te) + prefilter_quantize(Xlog[tr], Xlog[te]) for tr, te in folds]
    print(f"setup done ({time.time()-t0:.0f}s)")

    results = {}
    for name, tier, valid, y in targets:
        acc = {k: [] for k in ["comp", "expr", "both"]}
        for (tr, te, topg, Qtr, Qte) in cache:
            trv = tr[valid[tr]]; tev = te[valid[te]]
            ytr, yte = y[trv].astype(int), y[tev].astype(int)
            if yte.sum() == 0 or ytr.sum() < 2 or (~yte.astype(bool)).sum() == 0:
                continue
            # composition features (impute blast with train median, standardize on train)
            Ctr, Cte = COMP[trv].copy(), COMP[tev].copy()
            med = np.nanmedian(Ctr[:, -1])
            for Cm in (Ctr, Cte):
                Cm[np.isnan(Cm[:, -1]), -1] = med
            # drop (near-)constant columns on the train fold before standardizing
            keep = Ctr.std(0) > 1e-8
            Ctr, Cte = Ctr[:, keep], Cte[:, keep]
            sc = StandardScaler().fit(Ctr); Ctr, Cte = sc.transform(Ctr), sc.transform(Cte)
            # expression panel (CMIM on prefiltered quantized train rows for valid samples)
            Qtr_v, Qte_v = Qtr[valid[tr]], Qte[valid[te]]
            cols = MIS.forward_select(Qtr_v, ytr, NLEV, "cmim", n_select=PANEL, pool_size=400)
            Etr, Ete = V.onehot(Qtr_v[:, cols], NLEV), V.onehot(Qte_v[:, cols], NLEV)
            acc["comp"].append(logit_auc(Ctr, ytr, Cte, yte))
            acc["expr"].append(logit_auc(Etr, ytr, Ete, yte))
            acc["both"].append(logit_auc(np.hstack([Ctr, Etr]), ytr, np.hstack([Cte, Ete]), yte))
        if not acc["comp"]:
            continue
        m = {k: float(np.mean(v)) for k, v in acc.items()}
        gain = m["both"] - m["comp"]
        denom = max(m["both"] - 0.5, 1e-6)
        comp_frac = float(np.clip((m["comp"] - 0.5) / denom, 0, 1))
        results[name] = dict(tier=tier, n_pos=int(y[valid].sum()), n_folds=len(acc["comp"]),
                             auc_comp=m["comp"], auc_expr=m["expr"], auc_both=m["both"],
                             cell_intrinsic_gain=gain, compositional_frac=comp_frac,
                             cell_intrinsic_frac=1 - comp_frac)
        print(f"  {name:22s} comp={m['comp']:.2f} expr={m['expr']:.2f} both={m['both']:.2f} "
              f"gain={gain:+.2f} comp%={comp_frac:.0%}  ({time.time()-t0:.0f}s)")

    json.dump(results, open(os.path.join(RESULTS, "cell_intrinsic_ga2.json"), "w"), indent=2)
    make_figure(results)
    compare_to_vangalen(results)
    print(f"\nsaved results/cell_intrinsic_ga2.json ({time.time()-t0:.0f}s)")


def make_figure(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    NF.apply()
    TCOL = {"tier1 entity": NF.TIER["tier1 entity"], "tier2 mutation": NF.TIER["tier2 mutation"],
            "tier3 cytogenetic": NF.TIER["tier3 cytogenetic"]}
    TNAME = {"tier1 entity": "AML entity", "tier2 mutation": "MDS-related mutation",
             "tier3 cytogenetic": "MDS cytogenetics"}
    rows = [(n.split(" (")[0], v) for n, v in res.items() if v["auc_both"] >= 0.75]
    rows.sort(key=lambda r: r[1]["cell_intrinsic_gain"])
    fig, ax = plt.subplots(figsize=(NF.COL15, 0.235 * len(rows) + 1.1))
    y = np.arange(len(rows))
    for yi, (nm, v) in zip(y, rows):
        comp = v["auc_comp"] - 0.5
        gain = max(v["auc_both"] - v["auc_comp"], 0)
        ax.barh(yi, comp, color=NF.GREY_FILL, zorder=3)
        ax.barh(yi, gain, left=comp, color=TCOL[v["tier"]], zorder=3)
        ax.text(max(comp + gain, 0) + 0.008, yi, f"{v['cell_intrinsic_frac']:.0%}",
                va="center", ha="left", fontsize=6.0, color=TCOL[v["tier"]], fontweight="bold")
    ax.axvline(0, color=NF.INK, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=6.6)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("detection signal above chance   (AUC − 0.5)")
    NF.hgrid(ax, "x"); NF.despine(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=NF.GREY_FILL)] + \
              [plt.Rectangle((0, 0), 1, 1, color=c) for c in TCOL.values()]
    ax.legend(handles, ["compositional"] + [TNAME[t] for t in TCOL],
              loc="lower right", fontsize=6.0)
    fig.text(0.01, 1.005, "What drives each bulk leukemia signature?", fontsize=9,
             fontweight="bold", ha="left", va="bottom")
    fig.text(0.01, 0.978,
             f"grey = explained by {BEST_METHOD} cell-state composition + blast%    ·    "
             "color = cell-intrinsic (expression beyond composition);  label = % intrinsic",
             fontsize=6.3, color=NF.MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(os.path.join(RESULTS, "cell_intrinsic_ga2.png"))
    fig.savefig(os.path.join(RESULTS, "cell_intrinsic_ga2.pdf"))
    print("wrote results/cell_intrinsic_ga2.png")


def compare_to_vangalen(res_ga2):
    """Head-to-head: does the better GA2 composition absorb 'cell-intrinsic' signal?"""
    vg_path = os.path.join(RESULTS, "cell_intrinsic.json")
    if not os.path.exists(vg_path):
        print("(no van-Galen cell_intrinsic.json to compare against)")
        return
    vg = json.load(open(vg_path))
    rows = []
    for name, g in res_ga2.items():
        if name not in vg:
            continue
        v = vg[name]
        rows.append(dict(
            lesion=name, tier=g["tier"], n_pos=g["n_pos"],
            auc_comp_vg=v["auc_comp"], auc_comp_ga2=g["auc_comp"],
            auc_both_vg=v["auc_both"], auc_both_ga2=g["auc_both"],
            intrinsic_vg=v["cell_intrinsic_frac"], intrinsic_ga2=g["cell_intrinsic_frac"],
            d_intrinsic=g["cell_intrinsic_frac"] - v["cell_intrinsic_frac"],
            d_comp_auc=g["auc_comp"] - v["auc_comp"]))
    df = pd.DataFrame(rows).sort_values("intrinsic_ga2", ascending=False)
    df.to_csv(os.path.join(RESULTS, "cell_intrinsic_ga2_compare.csv"), index=False)
    print("\n=== van-Galen (VG) vs GA2 composition, intrinsic fraction ===")
    print(df[["lesion", "auc_comp_vg", "auc_comp_ga2", "intrinsic_vg", "intrinsic_ga2",
              "d_intrinsic"]].round(3).to_string(index=False))
    make_compare_figure(df)


def make_compare_figure(df):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    NF.apply()
    TCOL = {"tier1 entity": NF.TIER["tier1 entity"], "tier2 mutation": NF.TIER["tier2 mutation"],
            "tier3 cytogenetic": NF.TIER["tier3 cytogenetic"]}
    d = df[df[["auc_both_vg", "auc_both_ga2"]].max(1) >= 0.75].copy()
    d = d.sort_values("intrinsic_ga2")
    fig, axes = plt.subplots(1, 2, figsize=(NF.COL2, 0.245 * len(d) + 1.1))
    y = np.arange(len(d))
    # left: paired dumbbell, van-Galen -> GA2 intrinsic fraction
    ax = axes[0]
    for yi, r in zip(y, d.itertuples()):
        ax.plot([r.intrinsic_vg, r.intrinsic_ga2], [yi, yi], color="#CFCFCF", lw=1.4, zorder=1,
                solid_capstyle="round")
    ax.scatter(d["intrinsic_vg"], y, s=26, color=NF.GREY_FILL, zorder=2,
               label="van-Galen 9-score", edgecolors="white", linewidths=0.4)
    ax.scatter(d["intrinsic_ga2"], y, s=26, color=[TCOL[t] for t in d["tier"]], zorder=3,
               label=f"{BEST_METHOD} GA2 21-state", edgecolors="white", linewidths=0.4)
    ax.set_yticks(y); ax.set_yticklabels(d["lesion"], fontsize=6.4)
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlabel("cell-intrinsic fraction")
    ax.set_xlim(-0.03, 1.03)
    ax.set_title("Cell-intrinsic fraction shifts up under a purer composition axis")
    ax.legend(loc="lower right", fontsize=6.0)
    NF.hgrid(ax, "x"); NF.despine(ax)
    NF.panel(ax, "a")
    # right: composition-only AUC gained by using GA2
    ax = axes[1]
    order = d.sort_values("d_comp_auc")
    yy = np.arange(len(order))
    ax.barh(yy, order["d_comp_auc"], color=[TCOL[t] for t in order["tier"]], zorder=3)
    ax.set_yticks(yy); ax.set_yticklabels(order["lesion"], fontsize=6.4)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.axvline(0, color=NF.INK, lw=0.6)
    ax.set_xlabel("Δ composition-only AUC   (GA2 − van-Galen)")
    ax.set_title("GA2 mostly predicts composition worse → more signal is intrinsic")
    NF.hgrid(ax, "x"); NF.despine(ax)
    NF.panel(ax, "b")
    fig.text(0.5, 1.005, f"Does a better composition estimate ({BEST_METHOD} GA2) absorb cell-intrinsic signal?",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    fig.text(0.5, 0.978, "No — the van-Galen scores over-credited composition (they embed HLA I/II expression programs)",
             ha="center", va="bottom", fontsize=6.6, color=NF.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(os.path.join(RESULTS, "cell_intrinsic_ga2_compare.png"))
    fig.savefig(os.path.join(RESULTS, "cell_intrinsic_ga2_compare.pdf"))
    print("wrote results/cell_intrinsic_ga2_compare.png")


if __name__ == "__main__":
    main()
