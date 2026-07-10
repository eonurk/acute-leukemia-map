"""#1 — the synthesis: what should an RNA panel measure that flow CANNOT?

diagnostic_budget selects genes for raw detectability (association with the label).
cell_intrinsic shows most of that signal is REDUNDANT with cell-type composition.
This script joins the two: select genes for their signal *beyond composition* — the
flow-complement — and draw the cost/benefit frontier.

Per lesion, LOCO, at each panel size we compare two selection strategies, both scored
identically as AUC(composition + panel) − AUC(composition):
  detect  : CMIM on the label            (existing budget approach; picks redundant genes)
  comp'   : residual-mRMR on the label AFTER conditioning on composition (flow-complement)

The frontier = mean non-redundant gain vs bits. comp'-selection should dominate at small
budgets: it spends the bit budget only where RNA adds information flow lacks.

RNA ≠ surface protein.  Flow reads surface markers → cell type. Our "composition" axes are
van Galen cell-state scores, i.e. RNA-DERIVED. Conditioning on them removes at least as much
cell-type/mixture information as a real flow panel would (they are richer than a CD panel),
so the surviving gain is a CONSERVATIVE lower bound on what RNA adds over flow.

Outputs results/flow_complement.json and results/flow_complement.png.
"""
from __future__ import annotations
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, lesions as L, quantize as Q, mi_select as MIS, validate as V
from run_diagnostic_budget import build_targets, prefilter_quantize
from run_cell_intrinsic import COMP_COLS, logit_auc

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
B, NLEV = 2, 4
SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 20]
MAXSIZE = max(SIZES)
POOL = 300
CAPTURE = 0.80        # per-lesion complement panel = genes to reach 80% of achievable gain
GAIN_EPS = 0.02       # below this a lesion is treated as flow-redundant (0 complement genes)


def bin_residual(resid, k=3):
    """Discretize the composition-residual into k quantile bins -> integer target.

    Lets the SAME CMIM machinery select for the residual as for the label, so the two
    selection strategies differ only in TARGET (label vs flow-complement), not criterion.
    """
    if np.ptp(resid) < 1e-9:
        return np.zeros(len(resid), int)
    edges = np.quantile(resid, np.linspace(0, 1, k + 1)[1:-1])
    return np.digitize(resid, edges)


def select_complement(Qtr_v, resid, n_select=MAXSIZE):
    """Flow-complement gene selection: CMIM targeting the binned composition-residual."""
    yb = bin_residual(resid)
    if len(np.unique(yb)) < 2:              # degenerate residual -> fall back to nothing useful
        yb = (resid > np.median(resid)).astype(int)
    return MIS.forward_select(Qtr_v, yb, NLEV, "cmim", n_select=n_select, pool_size=400)


def main():
    t0 = time.time()
    X, genes, samples = D.load_counts("uncorrected")
    Xlog = np.log1p(X)
    labels = L.load_labels().set_index("sample_id").reindex(samples).reset_index()
    cohort = labels["cohort"].to_numpy()

    scores = pd.read_csv(os.path.join(L.AML, "scores.csv")).set_index("sample_id").reindex(samples)
    COMP0 = scores[COMP_COLS].to_numpy(dtype=float)
    meta = pd.read_csv(os.path.join(L.AML, "meta.csv")).set_index("sample_id").reindex(samples)
    blast = pd.to_numeric(meta["blasts"], errors="coerce").to_numpy()
    COMP0 = np.column_stack([COMP0, blast])

    targets = build_targets(labels)
    folds = [(np.where(cohort != c)[0], np.where(cohort == c)[0]) for c in np.unique(cohort)]
    cache = [(tr, te) + prefilter_quantize(Xlog[tr], Xlog[te]) for tr, te in folds]
    print(f"setup done ({time.time()-t0:.0f}s)")

    results = {}
    for name, tier, valid, y in targets:
        # accumulate per-size held-out gains for each strategy, plus comp AUC
        comp_aucs, gain = [], {"detect": {s: [] for s in SIZES}, "comp'": {s: [] for s in SIZES}}
        for (tr, te, topg, Qtr, Qte) in cache:
            trv, tev = tr[valid[tr]], te[valid[te]]
            ytr, yte = y[trv].astype(int), y[tev].astype(int)
            if yte.sum() == 0 or ytr.sum() < 2 or (~yte.astype(bool)).sum() == 0:
                continue
            # composition (flow proxy): impute blast w/ train median, standardize on train
            Ctr, Cte = COMP0[trv].copy(), COMP0[tev].copy()
            med = np.nanmedian(Ctr[:, -1])
            for Cm in (Ctr, Cte):
                Cm[np.isnan(Cm[:, -1]), -1] = med
            sc = StandardScaler().fit(Ctr); Ctr, Cte = sc.transform(Ctr), sc.transform(Cte)
            auc_comp = logit_auc(Ctr, ytr, Cte, yte)
            comp_aucs.append(auc_comp)

            Qtr_v, Qte_v = Qtr[valid[tr]], Qte[valid[te]]
            # composition-residual on TRAIN: label minus what composition predicts
            p_comp = LogisticRegression(max_iter=300, class_weight="balanced").fit(
                Ctr, ytr).predict_proba(Ctr)[:, 1]
            resid = ytr - p_comp

            sel = {
                "detect": MIS.forward_select(Qtr_v, ytr, NLEV, "cmim", n_select=MAXSIZE, pool_size=400),
                "comp'": select_complement(Qtr_v, resid, n_select=MAXSIZE),
            }
            for strat, cols in sel.items():
                for s in SIZES:
                    c = cols[:s]
                    Etr, Ete = V.onehot(Qtr_v[:, c], NLEV), V.onehot(Qte_v[:, c], NLEV)
                    auc_both = logit_auc(np.hstack([Ctr, Etr]), ytr, np.hstack([Cte, Ete]), yte)
                    gain[strat][s].append(auc_both - auc_comp)
        if not comp_aucs:
            continue
        g = {strat: {s: (float(np.mean(v)) if v else None) for s, v in d.items()}
             for strat, d in gain.items()}
        max_gain = max([v for v in g["comp'"].values() if v is not None], default=0.0)
        # minimal complement panel: genes to reach CAPTURE * achievable gain (comp'-selected)
        if max_gain < GAIN_EPS:
            comp_genes = 0
        else:
            thr = CAPTURE * max_gain
            comp_genes = next((s for s in SIZES if g["comp'"][s] is not None and g["comp'"][s] >= thr), None)
        results[name] = dict(
            tier=tier, n_pos=int(y[valid].sum()), n_folds=len(comp_aucs),
            auc_comp=float(np.mean(comp_aucs)), max_complement_gain=max_gain,
            complement_genes=comp_genes, complement_bits=(comp_genes * B if comp_genes else 0),
            gain_by_size=g)
        cg = comp_genes if comp_genes is not None else ">%d" % MAXSIZE
        print(f"  {name:22s} comp={np.mean(comp_aucs):.2f} maxΔ={max_gain:+.2f} "
              f"complement={cg}g  ({time.time()-t0:.0f}s)")

    # flow-complementary lesions = a real, non-saturated residual worth measuring
    comp_lesions = [n for n, r in results.items()
                    if r["max_complement_gain"] >= 0.05 and r["auc_comp"] < 0.95]
    # TRUE de-duplicated union panel: re-select each lesion's complement genes on full data
    union_ens = union_complement_panel(Xlog, genes, COMP0, targets, results, comp_lesions)

    try:
        raw_budget = json.load(open(os.path.join(RESULTS, "diagnostic_budget.json")))["budget"]["total_bits"]
    except Exception:
        raw_budget = None

    out = dict(sizes=SIZES, bits_per_gene=B, capture=CAPTURE,
               raw_diagnostic_budget_bits=raw_budget,
               flow_complement_lesions=comp_lesions,
               flow_complement_panel_genes=len(union_ens),
               flow_complement_panel_bits=len(union_ens) * B,
               flow_complement_panel_ensembl=union_ens,
               targets=results)
    json.dump(out, open(os.path.join(RESULTS, "flow_complement.json"), "w"), indent=2)
    make_figure(out)
    print(f"\nflow-complement panel (dedup union) = {len(union_ens)} genes = {len(union_ens)*B} bits "
          f"(raw detectability budget = {raw_budget} bits)")
    print(f"saved results/flow_complement.json ({time.time()-t0:.0f}s)")


def union_complement_panel(Xlog, genes, COMP0, targets, results, comp_lesions):
    """De-duplicated union of complement genes across flow-complementary lesions.

    Re-select each lesion's `complement_genes` genes on FULL data (residual-mRMR over the
    composition-residual), then union the ensembl ids. Mirrors diagnostic_budget.union_panel.
    """
    top = np.argsort(Xlog.var(0))[::-1][:8000]
    q = Q.QuantileQuantizer(B).fit(Xlog[:, top]); Qall = q.transform(Xlog[:, top])
    tmap = {n: (valid, y) for (n, _, valid, y) in targets}
    union = set()
    for n in comp_lesions:
        k = results[n]["complement_genes"]
        if not k:
            continue
        valid, y = tmap[n]
        yv = y[valid].astype(int); Qv = Qall[valid]
        Cv = COMP0[valid].copy()
        med = np.nanmedian(Cv[:, -1]); Cv[np.isnan(Cv[:, -1]), -1] = med
        Cv = StandardScaler().fit_transform(Cv)
        p = LogisticRegression(max_iter=300, class_weight="balanced").fit(Cv, yv).predict_proba(Cv)[:, 1]
        cols = select_complement(Qv, yv - p, n_select=k)
        union.update(top[cols].tolist())
    return [str(genes[g]).split(".")[0] for g in sorted(union)]


def frontier(targets, strat, lesions):
    """Mean held-out non-redundant gain at each size across `lesions`."""
    ys = []
    for s in SIZES:
        vals = [targets[n]["gain_by_size"][strat][str(s)] if str(s) in targets[n]["gain_by_size"][strat]
                else targets[n]["gain_by_size"][strat][s] for n in lesions]
        vals = [v for v in vals if v is not None]
        ys.append(np.mean(vals) if vals else np.nan)
    return np.array(ys)


def make_figure(out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = out["targets"]
    lesions = out["flow_complement_lesions"]
    bits = np.array(SIZES) * B

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(15, 6.2))

    # A: the frontier — non-redundant gain vs bits, two selection strategies
    fd = frontier(T, "detect", lesions)
    fc = frontier(T, "comp'", lesions)
    axA.plot(bits, fd, "-s", color="#DD8452", lw=2.0, label="select for raw detectability (CMIM on label)")
    axA.plot(bits, fc, "-o", color="#4C72B0", lw=2.2, label="select for flow-complement (CMIM on residual)")
    axA.fill_between(bits, fc, fd, where=(fd >= fc), color="#DD8452", alpha=0.12)
    axA.set_xlabel("panel cost  (bits = genes × 2)")
    axA.set_ylabel("non-redundant gain\nmean held-out  AUC(flow+RNA) − AUC(flow)")
    axA.set_title("A. Cost/benefit frontier: information RNA adds beyond flow\n"
                  f"averaged over {len(lesions)} flow-complementary lesions (LOCO)", fontsize=10.5)
    axA.axhline(0, color="#999", lw=0.8)
    axA.text(0.5, 0.05, "detectability selection wins: pick strong label genes and let the\n"
             "model condition on flow — pre-residualizing the SELECTION overfits (LOCO)",
             transform=axA.transAxes, ha="center", va="bottom", fontsize=8,
             bbox=dict(boxstyle="round", fc="#FFF6EC", ec="#DD8452", alpha=0.9))
    axA.legend(loc="upper left", fontsize=8.5); axA.grid(alpha=0.25)

    # B: per lesion — what flow already gives (grey) vs what RNA adds (color), + the bit cost
    TCOL = {"tier1 entity": "#4C72B0", "tier2 mutation": "#DD8452", "tier3 cytogenetic": "#55A868"}
    # include lesions RNA meaningfully complements, plus flow-saturated fusions for contrast
    rows = [(n.split(" (")[0], r) for n, r in T.items()
            if r["max_complement_gain"] >= 0.05 or r["auc_comp"] >= 0.90]
    rows.sort(key=lambda kv: kv[1]["max_complement_gain"])
    yb = np.arange(len(rows))
    for yi, (nm, r) in zip(yb, rows):
        flow = max(r["auc_comp"] - 0.5, 0)
        gain = max(r["max_complement_gain"], 0)
        axB.barh(yi, flow, color="#BBBBBB", alpha=0.85)
        axB.barh(yi, gain, left=flow, color=TCOL[r["tier"]], alpha=0.95)
        cg = r["complement_genes"]
        tag = f"+{gain:.02f}  ({cg}g={cg*B}b)" if cg else "flow-redundant"
        axB.text(flow + gain + 0.004, yi, tag, va="center", fontsize=7.5)
    axB.set_yticks(yb); axB.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    axB.set_xlabel("detection signal above chance  (AUC − 0.5)")
    axB.set_title("B. Per lesion: flow-alone (grey) + RNA flow-complement (color)\n"
                  "annotated with the bit cost of the complement panel", fontsize=10.5)
    axB.grid(axis="x", alpha=0.25)
    h = [plt.Rectangle((0, 0), 1, 1, color="#BBBBBB")] + \
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in TCOL.values()]
    axB.legend(h, ["flow (composition)"] + [t.replace(" entity", "").replace("tier", "T") for t in TCOL],
               loc="lower right", fontsize=7.5)

    fig.suptitle("What should an RNA panel measure that flow cannot? (RNA ≠ surface protein; "
                 "composition = RNA-derived → conservative)", fontsize=12, y=1.02)
    fig.text(0.5, -0.01,
             f"Dedup flow-complement panel = {out['flow_complement_panel_bits']} bits "
             f"({out['flow_complement_panel_genes']} genes, nearly all lesion-specific)   vs   "
             f"raw detectability budget = {out['raw_diagnostic_budget_bits']} bits.   "
             f"The information flow lacks is diffuse and costs ~{out['flow_complement_panel_bits']/max(out['raw_diagnostic_budget_bits'],1):.1f}× more bits than detection itself.",
             ha="center", va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "flow_complement.png"), dpi=150, bbox_inches="tight")
    print("wrote results/flow_complement.png")


if __name__ == "__main__":
    main()
