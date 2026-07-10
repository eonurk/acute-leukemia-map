"""3-panel scaling figure, adding effect-size -> cost with a fitted exponent.

A: max detection AUC vs prevalence (biology, not sample size)
B: genes-needed vs max AUC (detectable targets)
C: genes-needed vs per-lesion effect size (max single-gene Cohen's d), log-log fit
   -> turns "stronger signal, fewer genes" into a scaling exponent.
"""
from __future__ import annotations
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, lesions as L
from run_diagnostic_budget import build_targets, PREFILTER

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TCOL = {"tier1 entity": "#4C72B0", "tier2 mutation": "#DD8452", "tier3 cytogenetic": "#55A868"}
TLAB = {"tier1 entity": "tier1: recurrent genetic abn.",
        "tier2 mutation": "tier2: MDR mutation", "tier3 cytogenetic": "tier3: MDS cytogenetics"}


def max_cohens_d(Xlog, valid, y, top):
    """Max |Cohen's d| across prefiltered genes for a one-vs-rest target."""
    Xv = Xlog[valid][:, top]; yv = y[valid].astype(bool)
    p, n = Xv[yv], Xv[~yv]
    if len(p) < 2 or len(n) < 2:
        return np.nan
    sp = np.sqrt(((len(p) - 1) * p.var(0, ddof=1) + (len(n) - 1) * n.var(0, ddof=1))
                 / (len(p) + len(n) - 2))
    d = np.abs(p.mean(0) - n.mean(0)) / np.where(sp > 1e-9, sp, np.nan)
    return float(np.nanmax(d))


def main():
    X, genes, samples = D.load_counts("uncorrected")
    Xlog = np.log1p(X)
    top = np.argsort(Xlog.var(0))[::-1][:PREFILTER]
    labels = L.load_labels().set_index("sample_id").reindex(samples).reset_index()
    targets = build_targets(labels)
    d = json.load(open(os.path.join(RESULTS, "diagnostic_budget.json")))["targets"]

    rows = []
    for name, tier, valid, y in targets:
        t = d[name]
        rows.append(dict(name=name, tier=tier, n=t["n_pos"], folds=t["n_folds"],
                         auc=t["max_auc"], genes=t["genes_needed"],
                         d=max_cohens_d(Xlog, valid, y, top)))

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(19.5, 6.3))

    # A: AUC vs prevalence
    for tier in TCOL:
        rel = [r for r in rows if r["tier"] == tier and r["folds"] >= 3]
        un = [r for r in rows if r["tier"] == tier and r["folds"] < 3]
        axA.scatter([r["n"] for r in rel], [r["auc"] for r in rel], s=80, color=TCOL[tier],
                    label=TLAB[tier], alpha=0.9, edgecolor="white", linewidth=0.6)
        axA.scatter([r["n"] for r in un], [r["auc"] for r in un], s=80, facecolor="none",
                    edgecolor=TCOL[tier], linewidth=1.5)
    axA.axhline(0.90, ls="--", color="#C44E52", lw=1.2)
    rho, p = spearmanr([r["n"] for r in rows], [r["auc"] for r in rows])
    axA.text(0.03, 0.03, f"Spearman(n, AUC)={rho:+.2f} (p={p:.2f})\nprevalence ≠ detectability",
             transform=axA.transAxes, fontsize=8.5, va="bottom",
             bbox=dict(boxstyle="round", fc="white", ec="#ccc"))
    axA.set_xscale("log"); axA.set_xlabel("prevalence (n positive)"); axA.set_ylabel("max detection AUC")
    axA.set_title("A. Detectability ~ lesion type, not sample size", fontsize=10.5)
    axA.set_ylim(0.5, 1.03); axA.legend(loc="lower right", fontsize=8); axA.grid(alpha=0.25, which="both")

    # B: genes vs AUC (detectable)
    det = [r for r in rows if r["genes"] is not None]
    for tier in TCOL:
        pts = [r for r in det if r["tier"] == tier]
        axB.scatter([r["auc"] for r in pts], [r["genes"] for r in pts], s=90, color=TCOL[tier], alpha=0.9,
                    edgecolor="white", linewidth=0.6)
    for r in det:
        axB.annotate(r["name"].split(" (")[0], (r["auc"], r["genes"]),
                     textcoords="offset points", xytext=(5, 3), fontsize=7)
    axB.set_xlabel("max detection AUC"); axB.set_ylabel("genes needed (AUC 0.90)")
    axB.set_title("B. Detectable targets: stronger signal, fewer genes", fontsize=10.5); axB.grid(alpha=0.25)

    # C: genes vs effect size, log-log fit
    fit = [r for r in det if r["d"] and r["d"] > 0]
    lx = np.log10([r["d"] for r in fit]); ly = np.log10([r["genes"] for r in fit])
    b, a = np.polyfit(lx, ly, 1)
    xs = np.linspace(lx.min(), lx.max(), 50)
    axC.plot(10**xs, 10**(a + b * xs), color="#555", ls="--", lw=1.5, zorder=1,
             label=f"fit: genes ∝ d$^{{{b:.1f}}}$")
    for tier in TCOL:
        pts = [r for r in fit if r["tier"] == tier]
        axC.scatter([r["d"] for r in pts], [r["genes"] for r in pts], s=95, color=TCOL[tier],
                    alpha=0.9, edgecolor="white", linewidth=0.6, zorder=3)
    for r in fit:
        axC.annotate(r["name"].split(" (")[0], (r["d"], r["genes"]),
                     textcoords="offset points", xytext=(5, 3), fontsize=7)
    rC, pC = spearmanr([r["d"] for r in fit], [r["genes"] for r in fit])
    axC.set_xscale("log"); axC.set_yscale("log")
    axC.set_xlabel("effect size  (max single-gene |Cohen's d|)")
    axC.set_ylabel("genes needed (AUC 0.90)")
    axC.set_title(f"C. Cost scales with signal: exponent {b:.1f}\n"
                  f"Spearman(d, genes)={rC:+.2f} (p={pC:.2f})", fontsize=10.5)
    axC.legend(loc="upper right", fontsize=9); axC.grid(alpha=0.25, which="both")

    fig.suptitle("Scaling of AML lesion detectability and cost", fontsize=13, y=1.02)
    fig.tight_layout()
    out = os.path.join(RESULTS, "scaling_scatter.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)
    print(f"effect-size -> cost: genes ~ d^{b:.2f}; Spearman(d,genes)={rC:+.2f} (p={pC:.3f})")
    for r in sorted(det, key=lambda r: -(r["d"] or 0)):
        print(f"  {r['name']:22s} d={r['d']:.2f}  genes={r['genes']}  AUC={r['auc']:.2f}")


if __name__ == "__main__":
    main()
