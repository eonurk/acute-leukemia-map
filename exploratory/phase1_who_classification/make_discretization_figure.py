"""Does discretization preserve per-class separability? Depends on how many genes."""
from __future__ import annotations
import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
rep = json.load(open(os.path.join(RESULTS, "per_class_discretized.json")))
SHOW = ["RUNX1-RUNX1T1", "PML-RARA", "CBFB-MYH11", "CEBPA_bZIP_indel",
        "KMT2A", "NPM1", "GATA2, MECOM", "AML-MRC"]
COLORS = plt.cm.tab10.colors
XR = ["continuous", "2bit", "1bit"]; XL = ["continuous", "2 bit", "1 bit"]

fig, (a1, a5) = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
for ax, k, title in [(a1, "1", "Single marker gene"), (a5, "5", "5 marker genes")]:
    for i, c in enumerate(SHOW):
        ys = [rep[c][k][r] for r in XR]
        style = "--" if c == "AML-MRC" else "-"
        lw = 1.4 if c == "AML-MRC" else 2.0
        ax.plot([0, 1, 2], ys, marker="o", ms=6, lw=lw, ls=style,
                color=COLORS[i % 10], label=c)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(XL)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25); ax.set_ylim(0.45, 1.02)
    ax.axhline(0.95, color="#888", ls=":", lw=1)
a1.set_ylabel("held-out one-vs-rest AUC")
a5.legend(loc="lower left", fontsize=8, ncol=1)
fig.suptitle("Discretizing the markers: 1 gene loses a lot (esp. 1-bit); 5 genes recovers it\n"
             "at 2 bits × ~5 genes, discretized ≈ continuous — the redundancy buys back the "
             "resolution lost per gene", fontsize=11)
fig.tight_layout()
out = os.path.join(RESULTS, "discretization.png")
fig.savefig(out, dpi=150)
print("wrote", out)
