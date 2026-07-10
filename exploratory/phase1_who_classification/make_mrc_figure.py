"""AML-MRC dissolves into detectable molecular sub-entities when split by its
WHO-2022 defining lesions."""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# (lesion, 10-gene one-vs-rest AUC, category)
data = [
    ("SRSF2", 0.968, "splicing"), ("SF3B1", 0.927, "splicing"),
    ("ZRSR2", 0.919, "splicing"), ("del(5q)", 0.881, "cytogenetic"),
    ("STAG2", 0.867, "cohesin"), ("-7/del(7q)", 0.843, "cytogenetic"),
    ("BCOR", 0.773, "chromatin"), ("ASXL1", 0.770, "chromatin"),
    ("complex karyotype", 0.742, "cytogenetic"), ("U2AF1", 0.722, "splicing"),
    ("EZH2", 0.702, "chromatin"),
]
CMAP = {"splicing": "#4C72B0", "cytogenetic": "#DD8452",
        "cohesin": "#55A868", "chromatin": "#8172B3"}
data.sort(key=lambda r: r[1])
names = [d[0] for d in data]; aucs = [d[1] for d in data]; cols = [CMAP[d[2]] for d in data]

fig, ax = plt.subplots(figsize=(9, 6))
y = range(len(data))
ax.barh(list(y), aucs, color=cols, alpha=0.9)
for yi, a in zip(y, aucs):
    ax.text(a + 0.004, yi, f"{a:.2f}", va="center", fontsize=9)
# reference bands
ax.axvspan(0.95, 1.0, color="#999", alpha=0.12)
ax.text(0.975, len(data) - 0.5, "fusion-class\nlevel", ha="center", fontsize=8, color="#555")
ax.axvline(0.82, color="#C44E52", ls="--", lw=1.4)
ax.text(0.82, -0.8, 'AML-MRC as ONE blob\n(1-gene AUC 0.82, needs >34 genes)',
        color="#C44E52", fontsize=8, ha="center", va="top")
ax.set_yticks(list(y)); ax.set_yticklabels(names, fontsize=9.5)
ax.set_xlabel("transcriptomic detectability — one-vs-rest AUC, 10 genes, LOCO")
ax.set_xlim(0.5, 1.02)
ax.set_title("'AML-MRC' is ~10 detectable entities in a trench coat\n"
             "split by its WHO-2022 defining lesions, most separate cleanly "
             "(splicing-factor mutants rival fusions)", fontsize=10.5)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CMAP.values()]
ax.legend(handles, list(CMAP.keys()), loc="lower right", fontsize=9, title="lesion type")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
out = os.path.join(RESULTS, "mrc_lesions.png")
fig.savefig(out, dpi=150)
print("wrote", out)
