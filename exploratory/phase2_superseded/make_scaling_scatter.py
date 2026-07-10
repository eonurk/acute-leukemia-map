"""Scaling scatter plots from the per-target diagnostic budget.

Q: is a lesion's detectability driven by PREVALENCE (sample size) or by lesion TYPE
   (biology)? If AUC rose with n, it'd be a data problem; if it tracks tier instead,
   the hard tail is a biological ceiling.

Panel A: max detection AUC vs prevalence (n+), colored by tier.
Panel B: genes needed to reach AUC 0.90 vs max AUC (detectable targets) — signal vs cost.
"""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
d = json.load(open(os.path.join(RESULTS, "diagnostic_budget.json")))
TCOL = {"tier1 entity": "#4C72B0", "tier2 mutation": "#DD8452", "tier3 cytogenetic": "#55A868"}
TLAB = {"tier1 entity": "tier1: recurrent genetic abnormality",
        "tier2 mutation": "tier2: MDR mutation", "tier3 cytogenetic": "tier3: MDS cytogenetics"}

rows = []
for name, t in d["targets"].items():
    rows.append(dict(name=name, tier=t["tier"], n=t["n_pos"], folds=t["n_folds"],
                     auc=t["max_auc"], genes=t["genes_needed"]))

fig, (axA, axB) = plt.subplots(1, 2, figsize=(14.5, 6.4))

# ---- Panel A: AUC vs prevalence ----
for tier in TCOL:
    pts = [r for r in rows if r["tier"] == tier]
    rel = [r for r in pts if r["folds"] >= 3]
    unrel = [r for r in pts if r["folds"] < 3]
    axA.scatter([r["n"] for r in rel], [r["auc"] for r in rel], s=90, color=TCOL[tier],
                label=TLAB[tier], alpha=0.9, edgecolor="white", linewidth=0.6, zorder=3)
    axA.scatter([r["n"] for r in unrel], [r["auc"] for r in unrel], s=90, facecolor="none",
                edgecolor=TCOL[tier], linewidth=1.5, zorder=3)
axA.axhline(0.90, ls="--", color="#C44E52", lw=1.3)
axA.text(4.3, 0.905, "detectable (AUC 0.90)", color="#C44E52", fontsize=8.5)
# annotate the point of the story
for nm, dx, dy in [("complex (cyto)", 6, -0.03), ("RUNX1-RUNX1T1", 5, 0.01),
                   ("EZH2 (mut)", 4, 0.01), ("SRSF2 (mut)", 4, 0.015),
                   ("minus7_del7q (cyto)", -10, -0.04), ("CEBPA", 3, -0.03)]:
    r = next(r for r in rows if r["name"] == nm)
    axA.annotate(nm, (r["n"], r["auc"]), textcoords="offset points", xytext=(dx, dy*100),
                 fontsize=7.5, color="#333")
rho, p = spearmanr([r["n"] for r in rows], [r["auc"] for r in rows])
axA.text(0.03, 0.04, f"Spearman(n, AUC) = {rho:+.2f}  (p={p:.2f})\n→ prevalence does NOT predict detectability",
         transform=axA.transAxes, fontsize=9, va="bottom",
         bbox=dict(boxstyle="round", fc="white", ec="#ccc"))
axA.set_xscale("log")
axA.set_xlabel("prevalence  (n positive samples)")
axA.set_ylabel("max detection AUC (LOCO)")
axA.set_title("Detectability scales with lesion TYPE, not sample size", fontsize=11)
axA.set_ylim(0.5, 1.03)
axA.legend(loc="lower right", fontsize=8.5)
axA.grid(alpha=0.25, which="both")

# ---- Panel B: genes needed vs AUC (detectable only) ----
det = [r for r in rows if r["genes"] is not None]
for tier in TCOL:
    pts = [r for r in det if r["tier"] == tier]
    axB.scatter([r["auc"] for r in pts], [r["genes"] for r in pts], s=100, color=TCOL[tier],
                alpha=0.9, edgecolor="white", linewidth=0.6, label=TLAB[tier])
for r in det:
    axB.annotate(r["name"].replace(" (cyto)", "").replace(" (mut)", ""),
                 (r["auc"], r["genes"]), textcoords="offset points", xytext=(5, 3), fontsize=7.5)
axB.set_xlabel("max detection AUC")
axB.set_ylabel("genes needed to reach AUC 0.90")
axB.set_title("Among detectable targets: stronger signal → fewer genes", fontsize=11)
axB.grid(alpha=0.25)
axB.legend(loc="upper right", fontsize=8.5)

fig.suptitle("Scaling of AML lesion detectability", fontsize=13, y=1.01)
fig.tight_layout()
out = os.path.join(RESULTS, "scaling_scatter.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)
print(f"Spearman(prevalence, AUC) across all {len(rows)} targets = {rho:+.2f} (p={p:.2f})")
