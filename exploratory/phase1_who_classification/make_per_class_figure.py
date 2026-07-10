"""The 'hundreds of genes' is one messy category, not 11 clean ones."""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
rows = json.load(open(os.path.join(RESULTS, "per_class.json")))
CAP = 42  # display value for ">34"

items = []
for c, r in rows.items():
    reach = r["reach95"] if r["reach95"] else CAP
    if r["reach95"] is None and r["n"] < 15:
        cat = "rare / unlearnable (n<15)"; col = "#B0B0B0"
    elif r["reach95"] is None:
        cat = "heterogeneous category"; col = "#C44E52"
    else:
        cat = "clean marker (≤5 genes)"; col = "#4C72B0"
    items.append((c, r["n"], r["auc1"], reach, r["reach95"] is None, cat, col))
items.sort(key=lambda t: (t[3], -t[1]))

names = [f"{c}  (n={n})" for c, n, *_ in items]
vals = [t[3] for t in items]
cols = [t[6] for t in items]
y = np.arange(len(items))

fig, ax = plt.subplots(figsize=(9.5, 6))
ax.barh(y, vals, color=cols, alpha=0.9)
for yi, t in zip(y, items):
    lab = (">34" if t[4] else str(t[3])) + f"   (1-gene AUC {t[2]:.2f})" if t[2] else ">34"
    ax.text(t[3] + 0.5, yi, lab, va="center", fontsize=8.5)
ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
ax.set_xlabel("genes needed to detect this class at 0.95 AUC (one-vs-rest, LOCO)")
ax.set_xlim(0, CAP + 9)
ax.axvline(CAP, color="#888", ls=":", lw=1)
ax.text(CAP, len(items) - 0.4, " capped: >34", fontsize=8, color="#888")
ax.set_title("Why 'hundreds of genes for 11 classes' is misleading\n"
             "7 classes need ≤5 genes each; the budget is eaten by AML-MRC (a heterogeneous "
             "grab-bag)\nand a few classes with single-digit sample counts", fontsize=10.5)
# legend
seen = {}
for t in items:
    seen[t[5]] = t[6]
handles = [plt.Rectangle((0,0),1,1,color=c) for c in seen.values()]
ax.legend(handles, list(seen.keys()), loc="lower right", fontsize=9)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
out = os.path.join(RESULTS, "per_class.png")
fig.savefig(out, dpi=150)
print("wrote", out)
