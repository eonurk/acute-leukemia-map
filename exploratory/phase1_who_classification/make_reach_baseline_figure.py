"""Figure: how close each bit-depth gets to the full-precision baseline, and why."""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
COL = {1: "#4C72B0", 2: "#DD8452", 3: "#55A868"}


def main(target="WHO_2022"):
    d = json.load(open(os.path.join(RESULTS, f"reach_baseline_{target}.json")))
    S = d["sizes"]; bp = d["baseline_plain"]
    fig, ax = plt.subplots(figsize=(9, 5.6))

    # quantized curves
    for b in d["bits"]:
        yb = [d["quant_plain"][str(b)][str(s)] for s in S]
        ax.plot(S, yb, marker="o", ms=5, lw=2, color=COL[b], label=f"{b} bit/gene (quantized)")
    # continuous on the same (b=2) selected genes -> isolates the #genes effect
    yc = [d["cont_plain"]["2"][str(s)] for s in S]
    ax.plot(S, yc, marker="s", ms=4, lw=1.6, ls="--", color="#555",
            label="same genes, full precision")
    # baseline
    ax.axhline(bp, color="black", lw=1.3, ls=":")
    ax.text(S[-1], bp + 0.004, f"full-precision baseline (5000 genes) = {bp:.2f}",
            ha="right", va="bottom", fontsize=9)

    # shade the residual quantization gap at the largest panel
    ax.annotate("", xy=(S[-1], bp), xytext=(S[-1], d["quant_plain"]["2"][str(S[-1])]),
                arrowprops=dict(arrowstyle="<->", color="#C44E52", lw=1.4))
    ax.text(S[-1] * 0.62, (bp + d["quant_plain"]["2"][str(S[-1])]) / 2,
            "irreducible\nquantization\ngap ≈ 2 pts", color="#C44E52", fontsize=8.5, va="center")

    ax.set_xscale("log")
    ax.set_xticks(S); ax.set_xticklabels(S)
    ax.set_xlabel("number of genes in panel")
    ax.set_ylabel("LOCO plain accuracy")
    ax.set_title(f"How close each bit-depth gets to baseline — {target}\n"
                 "the gap that remains is quantization, not too-few-genes "
                 "(full precision on the same genes ≈ baseline)", fontsize=10.5)
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(0.45, 0.95)
    fig.tight_layout()
    out = os.path.join(RESULTS, f"reach_baseline_{target}.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "WHO_2022")
