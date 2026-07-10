"""THE reframing figure: measurement bits spent vs information bits recovered.

11 classes need only H(Y)=2.64 bits. An ideal (noiseless, non-redundant) code would
saturate that at ~3 measured bits. The transcriptome instead needs hundreds of
measured bits to recover ~2 information bits -> it is a redundant, noisy diagnostic
code. This is why "hundreds of genes for 11 classes" is a lot: measurement bits are
not information bits.
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
HY = 2.64
genes = np.array([3, 5, 10, 25, 50, 100, 200, 400])
meas = genes * 2
info = np.array([1.05, 1.24, 1.51, 1.67, 1.80, 1.93, 1.89, 2.00])

fig, ax = plt.subplots(figsize=(9, 5.6))
# ideal: every measured bit is an information bit, until H(Y) is saturated
xs = np.logspace(np.log10(2), np.log10(800), 200)
ax.plot(xs, np.minimum(xs, HY), color="#888", ls="--", lw=1.5,
        label="ideal code (1 measured bit = 1 info bit)")
ax.axhline(HY, color="black", ls=":", lw=1.2)
ax.text(800, HY + 0.03, f"H(Y) = {HY} bits  (information needed for 11 classes)",
        ha="right", va="bottom", fontsize=9)
ax.plot(meas, info, marker="o", ms=6, lw=2.2, color="#DD8452",
        label="transcriptome (mRMR panel @ 2 bits)")
for m, i, g in zip(meas, info, genes):
    if g in (3, 25, 100, 400):
        ax.annotate(f"{g} genes\n{i/m:.0%} eff.", (m, i), textcoords="offset points",
                    xytext=(4, -20), fontsize=8, color="#B5651D")
ax.annotate("ideal saturates\nH(Y) at ~3 bits", (3, 2.64), textcoords="offset points",
            xytext=(6, 6), fontsize=8.5, color="#555")
ax.set_xscale("log")
ax.set_xlabel("measurement bits spent  (genes × bits/gene)")
ax.set_ylabel("information recovered  I(Ŷ;Y)  [bits]")
ax.set_title("Why hundreds of genes for 11 classes: measurement bits ≠ information bits\n"
             "information saturates ~2 bits; the rest is redundancy and noise", fontsize=10.5)
ax.set_ylim(0, 2.9); ax.set_xlim(2, 900)
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.25, which="both")
fig.tight_layout()
out = os.path.join(RESULTS, "efficiency.png")
fig.savefig(out, dpi=150)
print("wrote", out)
