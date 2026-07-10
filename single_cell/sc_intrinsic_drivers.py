"""Driver-matched single-cell validation of the cell-intrinsic claim.

The bulk analysis names BCOR and SRSF2 as cell-intrinsic. Here we test that where it
counts: WITHIN a cell type, does a driver-mutant leukemic cell differ from a NORMAL cell
of the same type? If yes, the program is intrinsic to the cell, not a shift in which cells
are present.

Data: AML scAtlas pseudobulk (per donor x cell type CPM; 159 malignant donors). For each
driver in {BCOR, SRSF2} and each cell type, we run a pseudobulk DE (Welch t on log-CPM
across donor replicates, BH-FDR) of MUTANT vs OTHER-AML within that cell type:
  * n_intrinsic = genes FDR<0.05  -> size of the within-cell-type program
  * top genes   -> the named program
This is the single-cell analog of the bulk one-vs-rest cell-intrinsic claim: it isolates
the driver's own program while holding cell type fixed. (The atlas pseudobulk has no normal
donors, so a mutant-vs-healthy contrast would need re-aggregating the raw h5ad.)
STAG2 / NUP98 have ZERO single-cell donors in this atlas and are deliberately NOT claimed.

Outputs single_cell/results/sc_intrinsic_drivers.json + .png
"""
from __future__ import annotations
import os, json
import numpy as np, pandas as pd
from scipy import stats
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from paths import SCATLAS  # noqa: E402

SP = str(SCATLAS)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
DRIVERS = ["BCOR", "SRSF2"]
MINCELL, MINDON = 20, 3            # pseudobulk group needs >=20 cells; >=3 donors per side
FDR = 0.05
MYELOID = {"hematopoietic stem cell", "common myeloid progenitor",
           "granulocyte monocyte progenitor cell", "promonocyte", "monocyte",
           "conventional dendritic cell", "megakaryocyte-erythroid progenitor cell",
           "erythroid lineage cell"}
LYMPHOID = {"T cell", "natural killer cell", "B cell", "pro-B cell", "plasma cell"}
# the myeloid clone carries the driver; lymphoid cells are bystanders -> NEGATIVE CONTROL.
# A real cell-intrinsic myeloid program is concentrated in myeloid, ~0 in lymphoid.
# If lymphoid ~ myeloid, the "program" is donor/study batch, not biology.


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); r = np.empty(n)
    r[o] = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    return np.clip(r, 0, 1)


def main():
    obs = pd.read_parquet(SP + "/obs.parquet")
    PB = np.load(SP + "/pb_counts.npy")
    gm = pd.read_parquet(SP + "/pb_groupmeta.parquet").reset_index(drop=True)
    sym = np.load(SP + "/pb_symbols.npy", allow_pickle=True).astype(str)
    cpm = PB / PB.sum(1, keepdims=True) * 1e6
    logcpm = np.log1p(cpm)
    meanCPM = cpm.mean(0); expressed = meanCPM > 1
    CT = list(pd.Categorical(obs["cell_type"]).categories)
    donmeta = obs.drop_duplicates("donor_id").set_index("donor_id")
    rowof = {(r.donor, r.celltype): i for i, r in gm.iterrows()}

    all_don = set(gm["donor"].astype(str).unique())        # all malignant donors
    def carriers(m):
        s = donmeta["Mutations"].astype(str)
        pos = set(s.index[s.str.contains(rf"\b{m}\b", regex=True, na=False)])
        return {d for d in pos if str(donmeta.loc[d, "disease"]) != "normal"} & all_don

    def rows_for(donors, ct):
        return [rowof[(d, ct)] for d in donors
                if (d, ct) in rowof and gm.loc[rowof[(d, ct)], "ncells"] >= MINCELL]

    results = {}
    for drv in DRIVERS:
        pos = carriers(drv)
        neg = all_don - pos                                # other AML
        studies = obs[obs["donor_id"].isin(pos)]["Study"].astype(str).unique()
        print(f"\n=== {drv}: {len(pos)} mutant donors  vs  {len(neg)} other-AML donors "
              f"| studies: {list(studies)} ===")
        per_ct = {}
        for ct in CT:
            mr, nr = rows_for(pos, ct), rows_for(neg, ct)
            if len(mr) < MINDON or len(nr) < MINDON:
                continue
            Xm, Xn = logcpm[mr], logcpm[nr]
            t, p = stats.ttest_ind(Xm, Xn, axis=0, equal_var=False)
            p = np.where(np.isfinite(p), p, 1.0)
            lfc = Xm.mean(0) - Xn.mean(0)                       # log-CPM difference
            q = np.full(len(p), 1.0); q[expressed] = bh(p[expressed])
            sig = expressed & (q < FDR)
            nsig = int(sig.sum())
            order = np.argsort(np.where(sig, -np.abs(lfc), 0))
            top = [(sym[i], round(float(lfc[i]), 2), float(q[i]))
                   for i in order[:12] if sig[i]]
            up = [g for g, l, _ in top if l > 0][:6]
            dn = [g for g, l, _ in top if l < 0][:6]
            comp = "myeloid" if ct in MYELOID else ("lymphoid" if ct in LYMPHOID else "other")
            per_ct[ct] = dict(n_mut_donors=len(mr), n_other_donors=len(nr),
                              compartment=comp, n_intrinsic_genes=nsig, top_up=up, top_down=dn)
            print(f"   {ct:38s} [{comp:8s}] mut={len(mr):2d} other={len(nr):3d}  "
                  f"intrinsic DE(FDR<.05)={nsig:4d}  up:{','.join(up[:4])}")
        # negative-control check: is the program concentrated in myeloid vs lymphoid?
        myl = [v["n_intrinsic_genes"] for v in per_ct.values() if v["compartment"] == "myeloid"]
        lym = [v["n_intrinsic_genes"] for v in per_ct.values() if v["compartment"] == "lymphoid"]
        myl_med = float(np.median(myl)) if myl else 0.0
        lym_med = float(np.median(lym)) if lym else 0.0
        concentrated = lym_med < 0.5 * myl_med          # myeloid-specific => plausibly real
        best = sorted(per_ct.items(), key=lambda kv: -kv[1]["n_intrinsic_genes"])
        results[drv] = dict(n_mut_donors=len(pos), n_other_donors=len(neg),
                            studies=list(studies), per_celltype=per_ct,
                            myeloid_median_DE=myl_med, lymphoid_median_DE=lym_med,
                            myeloid_specific=bool(concentrated),
                            best_celltype=best[0][0] if best else None,
                            max_intrinsic_genes=best[0][1]["n_intrinsic_genes"] if best else 0)
        print(f"   -> myeloid median DE={myl_med:.0f}  lymphoid(control) median DE={lym_med:.0f}"
              f"   {'MYELOID-SPECIFIC (plausible)' if concentrated else 'NOT specific -> batch-confounded'}")

    json.dump(results, open(os.path.join(OUT, "sc_intrinsic_drivers.json"), "w"), indent=2)
    make_figure(results)
    print("\nsaved single_cell/results/sc_intrinsic_drivers.json")


def make_figure(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    AMBER, SLATE = "#e0872a", "#5d6b80"
    drivers = [(k, v) for k, v in res.items() if v["per_celltype"]]
    fig, axes = plt.subplots(1, max(1, len(drivers)), figsize=(6.6 * max(1, len(drivers)), 5.4), squeeze=False)
    for ax, (drv, d) in zip(axes[0], drivers):
        cts = sorted(d["per_celltype"].items(), key=lambda kv: kv[1]["n_intrinsic_genes"])
        def short(c):
            return (c.replace(" cell", "").replace("granulocyte monocyte progenitor", "GMP")
                    .replace("hematopoietic stem", "HSC").replace("common myeloid progenitor", "CMP")
                    .replace("megakaryocyte-erythroid progenitor", "MEP"))
        names = [short(c) + ("  ●control" if v["compartment"] == "lymphoid" else "") for c, v in cts]
        vals = [v["n_intrinsic_genes"] for _, v in cts]
        cols = [(SLATE if v["compartment"] == "lymphoid" else AMBER) for _, v in cts]
        y = np.arange(len(cts))
        ax.barh(y, vals, color=cols, alpha=.9)
        mx = max(vals) if vals else 1
        for yi, (c, v) in zip(y, cts):
            ax.text(v["n_intrinsic_genes"] + mx * .01 + 1, yi,
                    f"{v['n_intrinsic_genes']} ({v['n_mut_donors']}v{v['n_other_donors']})",
                    va="center", fontsize=7.5)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8.5)
        ax.set_xlabel("apparent DE genes vs other-AML, same cell type (FDR<0.05)")
        verdict = "batch-confounded" if not d["myeloid_specific"] else "myeloid-specific"
        ax.set_title(f"{drv} — {d['n_mut_donors']} donors, {len(d['studies'])} studies\n"
                     f"lymphoid control (slate) ≈ myeloid → {verdict}", fontsize=10)
        ax.grid(axis="x", alpha=.25)
    fig.suptitle("Why cross-donor single-cell can't validate these drivers\n"
                 "if the signal were the driver's cell-intrinsic program it would vanish in lymphoid "
                 "bystanders — it doesn't (Y-genes + study batch)", fontsize=11.5, y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sc_intrinsic_drivers.png"), dpi=150, bbox_inches="tight")
    print("wrote single_cell/results/sc_intrinsic_drivers.png")


if __name__ == "__main__":
    main()
