"""Render headline figures from results/frontier_*.json."""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")

COL = {1: "#4C72B0", 2: "#DD8452", 3: "#55A868", 4: "#C44E52"}


def fig_frontier(tag="corrected_WHO_2022"):
    d = json.load(open(os.path.join(RESULTS, f"frontier_{tag}.json")))
    ps = d["panel_sizes"]
    fig, ax = plt.subplots(figsize=(8, 5.2))

    for b in d["bits"]:
        row = d["frontier_bacc"][str(b)]
        std = d["frontier_bacc_std"][str(b)]
        xbits = [p * b for p in ps]
        yb = [row[str(p)] for p in ps]
        eb = [std[str(p)] for p in ps]
        ax.errorbar(xbits, yb, yerr=eb, marker="o", ms=4, lw=1.8, capsize=2,
                    color=COL[b], label=f"{b} bit/gene", alpha=0.9)

    ceil = d["ceiling"]["bacc"]
    ax.axhline(ceil, ls="--", color="black", lw=1.2)
    ax.text(ax.get_xlim()[1], ceil + 0.008,
            f"full-precision ceiling ({d['ceiling']['n_genes']} genes)  {ceil:.2f}",
            ha="right", va="bottom", fontsize=8.5)

    # Bayes bracket (in-distribution) as a balanced-accuracy-agnostic band note
    ax.set_xscale("log")
    ax.set_xlabel("total measurement budget  (genes × bits/gene)")
    ax.set_ylabel("LOCO balanced accuracy  (macro recall)")
    ax.set_title(f"Accuracy vs measurement bits — WHO-2022, {d['n_classes']} classes, "
                 f"n={d['n_samples']}  (H(Y)={d['HY_bits']:.2f} bits)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(title="resolution", loc="lower right", fontsize=9)
    ax.set_ylim(0, max(0.85, ceil + 0.05))
    fig.tight_layout()
    out = os.path.join(RESULTS, f"frontier_{tag}.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)

    # console: knee + bracket
    k = d["knee"]; s = k["sandwich"]
    print(f"\nknee ~ {k['panel_size']} genes @ 2 bits = {k['bits_b2']} bits")
    print(f"  I(Yhat;Y) = {k['confusion_mi']['mi_bits']:.2f} bits of {d['HY_bits']:.2f} "
          f"(>= this much diagnostic info is present; DPI lower bound)")
    print(f"  Bayes error (plain) bracket: [{s['bayes_lower']:.1%}, {s['bayes_upper']:.1%}]"
          f"   in-distribution 1-NN={s['nn_error']:.1%}; LOCO 1-NN transfer={s['nn_loco_transfer']:.1%}")


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "corrected_WHO_2022"
    fig_frontier(tag)
