"""Capstone: every selection method we tried, ranked. Simpler MI filters win
under cross-cohort validation; powerful methods overfit the selection and transfer worse.
"""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
sm = json.load(open(os.path.join(RESULTS, "selection_methods.json")))["results"]["25"]
adv = json.load(open(os.path.join(RESULTS, "selection_advanced.json")))

# unified set at 25 genes @ 2 bits (same LOCO eval)
data = [
    ("univariate MI",        sm["univariate"]["plain"], sm["univariate"]["info_bits"], "filter"),
    ("wrapper (direct acc)", adv["wrapper"]["plain"],   adv["wrapper"]["info_bits"],   "wrapper"),
    ("JMI",                  sm["JMI"]["plain"],         sm["JMI"]["info_bits"],        "filter"),
    ("RandomForest imp.",    adv["RandomForest"]["plain"], adv["RandomForest"]["info_bits"], "embedded"),
    ("mRMR",                 adv["mRMR"]["plain"],       adv["mRMR"]["info_bits"],      "filter"),
    ("CMIM (best)",          adv["CMIM"]["plain"],       adv["CMIM"]["info_bits"],      "filter"),
]
data.sort(key=lambda r: r[1])
names = [d[0] for d in data]; plain = [d[1] for d in data]; info = [d[2] for d in data]
cmap = {"filter": "#4C72B0", "embedded": "#55A868", "wrapper": "#C44E52"}
cols = [cmap[d[3]] for d in data]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
y = np.arange(len(names))
ax1.barh(y, plain, color=cols, alpha=0.9)
for yi, p in zip(y, plain):
    ax1.text(p + 0.004, yi, f"{p:.3f}", va="center", fontsize=9)
ax1.set_yticks(y); ax1.set_yticklabels(names, fontsize=9.5)
ax1.set_xlabel("LOCO plain accuracy (25 genes @ 2 bits)")
ax1.set_xlim(0.6, 0.86)
ax1.set_title("Accuracy by selection method", fontsize=11)
ax1.grid(axis="x", alpha=0.25)

ax2.barh(y, info, color=cols, alpha=0.9)
for yi, m in zip(y, info):
    ax2.text(m + 0.01, yi, f"{m:.2f}", va="center", fontsize=9)
ax2.set_yticks(y); ax2.set_yticklabels([])
ax2.axvline(2.64, color="black", ls=":", lw=1.2)
ax2.text(2.64, -0.6, "H(Y)=2.64", fontsize=8, ha="center")
ax2.set_xlabel("information recovered I(Ŷ;Y) [bits]")
ax2.set_xlim(1.2, 2.75)
ax2.set_title("Information recovered by selection method", fontsize=11)
ax2.grid(axis="x", alpha=0.25)

handles = [plt.Rectangle((0,0),1,1,color=cmap[k]) for k in ["filter","embedded","wrapper"]]
ax1.legend(handles, ["MI filter","tree embedded","classifier wrapper"], loc="lower right", fontsize=9)
fig.suptitle("Simpler MI filters beat 'stronger' methods under cross-cohort transfer\n"
             "(tree ensembles & wrappers overfit the selection to training cohorts)", fontsize=11.5)
fig.tight_layout()
out = os.path.join(RESULTS, "selection_ladder.png")
fig.savefig(out, dpi=150)
print("wrote", out)
