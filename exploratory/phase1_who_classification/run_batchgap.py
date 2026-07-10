"""Corrected vs uncorrected on the SHARED gene set = batch-leakage gap.

Both matrices are restricted to the 41,862 genes they share (corrected is a strict
subset of uncorrected's gene space), so any accuracy difference is batch, not gene
coverage. Surplus accuracy on uncorrected under LOCO is cohort artifact, not biology.
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D
import run_frontier as RF

RESULTS = RF.RESULTS


def main():
    shared = D.shared_genes("corrected", "uncorrected")
    print(f"shared genes: {len(shared)}")
    RF.run("corrected", "WHO_2022", genes_keep=shared, tag_suffix="_shared")
    RF.run("uncorrected", "WHO_2022", genes_keep=shared, tag_suffix="_shared")

    dc = json.load(open(os.path.join(RESULTS, "frontier_corrected_WHO_2022_shared.json")))
    du = json.load(open(os.path.join(RESULTS, "frontier_uncorrected_WHO_2022_shared.json")))
    ps = dc["panel_sizes"]

    fig, ax = plt.subplots(figsize=(8, 5.2))
    for d, name, color in [(du, "uncorrected (batch present)", "#C44E52"),
                           (dc, "corrected (batch removed)", "#4C72B0")]:
        xb = [p * 2 for p in ps]
        yb = [d["frontier_bacc"]["2"][str(p)] for p in ps]
        ax.plot(xb, yb, marker="o", ms=4, lw=1.9, color=color, label=name)
    # shade the gap
    yb_u = np.array([du["frontier_bacc"]["2"][str(p)] for p in ps])
    yb_c = np.array([dc["frontier_bacc"]["2"][str(p)] for p in ps])
    xb = [p * 2 for p in ps]
    ax.fill_between(xb, yb_c, yb_u, where=(yb_u > yb_c), color="#C44E52", alpha=0.12,
                    label="batch-leakage gap")
    ax.set_xscale("log")
    ax.set_xlabel("total measurement budget  (genes × 2 bits)")
    ax.set_ylabel("LOCO balanced accuracy")
    ax.set_title("Batch-leakage gap — corrected vs uncorrected (shared 41,862 genes, b=2)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out = os.path.join(RESULTS, "batchgap.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)

    gaps = yb_u - yb_c
    print("\nbalanced-accuracy gap (uncorrected - corrected) by panel size:")
    for p, g in zip(ps, gaps):
        print(f"  {p:3d} genes: {g:+.3f}")
    print(f"mean gap = {gaps.mean():+.3f}  (positive = apparent accuracy that is batch artifact)")


if __name__ == "__main__":
    main()
