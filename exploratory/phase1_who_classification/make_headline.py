"""The single headline figure: information limits of molecular AML diagnosis.

Left  — what the transcriptome can diagnose: every WHO-2022 defining lesion by
        max detection AUC (LOCO), split at 0.90 into 'readable' vs 'ceiling',
        with the gene cost annotated for the readable ones.
Right — the ceiling is biology, not sample size: AUC vs prevalence (n.s.).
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
budget = d["budget"]
TCOL = {"tier1 entity": "#4C72B0", "tier2 mutation": "#DD8452", "tier3 cytogenetic": "#55A868"}
TLAB = {"tier1 entity": "recurrent genetic abnormality",
        "tier2 mutation": "MDR mutation", "tier3 cytogenetic": "MDS cytogenetics"}

rows = []
for name, t in d["targets"].items():
    rows.append(dict(name=name.replace(" (mut)", "").replace(" (cyto)", ""),
                     tier=t["tier"], n=t["n_pos"], folds=t["n_folds"],
                     auc=t["max_auc"], genes=t["genes_needed"]))
rows.sort(key=lambda r: r["auc"])

fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 8), gridspec_kw={"width_ratios": [1.15, 1]})

# ---- Left: detectability map ----
axL.axvspan(0.5, 0.90, color="#C44E52", alpha=0.06)
axL.axvspan(0.90, 1.0, color="#55A868", alpha=0.06)
y = np.arange(len(rows))
for yi, r in zip(y, rows):
    c = TCOL[r["tier"]]
    axL.plot([0.5, r["auc"]], [yi, yi], color=c, lw=1.5, alpha=0.5, zorder=1)
    face = c if r["folds"] >= 3 else "white"
    axL.scatter(r["auc"], yi, s=70, color=c, facecolor=face, edgecolor=c,
                linewidth=1.5, zorder=3)
    if r["genes"] is not None:
        axL.text(r["auc"] + 0.008, yi, f"{r['genes']}g", va="center", fontsize=8, color="#333")
axL.axvline(0.90, color="#444", ls="--", lw=1.3)
axL.text(0.905, len(rows) - 0.5, "readable →", fontsize=9, color="#2f7d32", va="top")
axL.text(0.895, len(rows) - 0.5, "← ceiling", fontsize=9, color="#a4373a", va="top", ha="right")
axL.set_yticks(y); axL.set_yticklabels([r["name"] for r in rows], fontsize=8.5)
axL.set_xlabel("max detection AUC from expression  (leave-one-cohort-out)")
axL.set_xlim(0.5, 1.05); axL.set_ylim(-0.8, len(rows) - 0.2)
axL.set_title("What the transcriptome can diagnose", fontsize=12, weight="bold")
handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TCOL[t],
           markersize=9, label=TLAB[t]) for t in TCOL]
axL.legend(handles=handles, loc="lower right", fontsize=8.5, framealpha=0.95)
axL.grid(axis="x", alpha=0.2)

# ---- Right: biology not data ----
for tier in TCOL:
    rel = [r for r in rows if r["tier"] == tier and r["folds"] >= 3]
    un = [r for r in rows if r["tier"] == tier and r["folds"] < 3]
    axR.scatter([r["n"] for r in rel], [r["auc"] for r in rel], s=85, color=TCOL[tier],
                alpha=0.9, edgecolor="white", linewidth=0.6)
    axR.scatter([r["n"] for r in un], [r["auc"] for r in un], s=85, facecolor="none",
                edgecolor=TCOL[tier], linewidth=1.5)
axR.axhline(0.90, ls="--", color="#444", lw=1.2)
for nm, dx, dy in [("complex", 8, -0.028), ("GATA2, MECOM", 6, 0.012), ("EZH2", 5, -0.02)]:
    r = next(r for r in rows if r["name"] == nm)
    axR.annotate(nm, (r["n"], r["auc"]), textcoords="offset points", xytext=(dx, dy * 100), fontsize=8)
rho, p = spearmanr([r["n"] for r in rows], [r["auc"] for r in rows])
axR.text(0.03, 0.03, f"prevalence vs detectability:\nSpearman {rho:+.2f} (p={p:.2f}, n.s.)",
         transform=axR.transAxes, fontsize=9, va="bottom",
         bbox=dict(boxstyle="round", fc="white", ec="#ccc"))
axR.set_xscale("log"); axR.set_xlabel("prevalence (n positive samples)")
axR.set_ylabel("max detection AUC"); axR.set_ylim(0.5, 1.03)
axR.set_title("The ceiling is biology, not sample size", fontsize=12, weight="bold")
axR.grid(alpha=0.25, which="both")

n_read = sum(1 for r in rows if r["genes"] is not None)
fig.suptitle(
    f"Information limits of molecular AML diagnosis   |   {n_read}/{len(rows)} lesions readable "
    f"from expression → {budget['n_unique_genes']}-gene / {budget['total_bits']}-bit panel; "
    f"the rest is a bulk-RNA-seq ceiling",
    fontsize=12.5, y=1.0)
fig.tight_layout()
out = os.path.join(RESULTS, "headline.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)


if __name__ == "__main__":
    pass
