"""Per-gene frontier: accuracy vs NUMBER OF GENES (the real assay budget axis).

Two panels:
  left  = balanced accuracy (macro recall; every class weighted equally -> dragged
          down by the tiny rare classes LOCO can't learn)
  right = plain accuracy (fraction of patients correct -> what a clinic sees)

Both show one line per resolution b, the full-precision ceiling, and the
recommended operating point (2 bits x 25 genes).
"""
from __future__ import annotations
import os, sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
COL = {1: "#4C72B0", 2: "#DD8452", 3: "#55A868", 4: "#C44E52"}


def main(tag="corrected_WHO_2022"):
    d = json.load(open(os.path.join(RESULTS, f"frontier_{tag}.json")))
    ps = d["panel_sizes"]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.4), sharex=True)

    for ax, key, ceil, title in [
        (axL, "frontier_bacc", d["ceiling"]["bacc"],
         "Balanced accuracy (all 11 classes weighted equally)"),
        (axR, "frontier_acc", d["ceiling"]["acc"],
         "Plain accuracy (fraction of patients correct)")]:
        for b in d["bits"]:
            yb = [d[key][str(b)][str(p)] for p in ps]
            ax.plot(ps, yb, marker="o", ms=4, lw=1.9, color=COL[b], label=f"{b} bit/gene")
        ax.axhline(ceil, ls="--", color="black", lw=1.1)
        ax.text(ps[-1], ceil + 0.006, f"ceiling {ceil:.2f}", ha="right", va="bottom",
                fontsize=8.5)
        # recommended operating point: 2 bit x 25 genes
        yop = d[key]["2"]["25"]
        ax.scatter([25], [yop], s=170, facecolor="none", edgecolor="#DD8452",
                   linewidth=2.2, zorder=5)
        ax.annotate(f"recommended\n2 bit × 25 genes\n= {yop:.2f}", (25, yop),
                    textcoords="offset points", xytext=(8, -38), fontsize=8.5,
                    color="#B5651D")
        ax.set_xscale("log")
        ax.set_xticks(ps); ax.set_xticklabels(ps)
        ax.set_xlabel("number of genes in panel  (= number of antibodies/primers)")
        ax.set_title(title, fontsize=10.5)
        ax.grid(alpha=0.25, which="both")
        ax.set_ylim(0, 1.0)
    axL.set_ylabel("LOCO accuracy")
    axL.legend(title="resolution", loc="lower right", fontsize=8.5)
    fig.suptitle(f"Per-gene frontier — WHO-2022, {d['n_classes']} classes, n={d['n_samples']}",
                 fontsize=12)
    fig.tight_layout()
    out = os.path.join(RESULTS, "pergene_frontier.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)
    print(f"\nAt 25 genes, 2 bits:  balanced acc={d['frontier_bacc']['2']['25']:.3f}   "
          f"plain acc={d['frontier_acc']['2']['25']:.3f}")
    print(f"Ceilings (5000 genes):  balanced={d['ceiling']['bacc']:.3f}   "
          f"plain={d['ceiling']['acc']:.3f}")


if __name__ == "__main__":
    main()
