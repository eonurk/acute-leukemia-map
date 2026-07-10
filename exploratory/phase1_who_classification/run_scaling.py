"""Figure 2: bits-needed vs label entropy H(Y), across diagnostic granularities.

Granularities (increasing entropy):
  coarse     : 4 pooled groups (CBF/APL, NPM1/CEBPA, rearranged, MRC)  [defensible]
  WHO_2022   : 11 genetic classes                                       [defensible headline]
  clusters   : 17 transcriptomic clusters                              [CIRCULAR - caveat]

'bits-needed' = smallest total-bit budget at which the achievable frontier
(running max balanced accuracy over all b, panel sizes at <= that budget) reaches
90% of that granularity's own full-precision ceiling. This asks: as the diagnostic
distinction gets finer, does the minimal measurement grow, and how fast?
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import run_frontier as RF
RESULTS = RF.RESULTS

TARGETS = [("coarse", "coarse (4 grp)", "#4C72B0", True),
           ("WHO_2022", "WHO-2022 (11)", "#DD8452", True),
           ("clusters", "clusters (17)", "#999999", False)]
FRAC = 0.90


def achievable_frontier(d):
    """Return sorted (bits, running-max balanced accuracy) envelope."""
    pts = []
    for b in d["bits"]:
        for ps in d["panel_sizes"]:
            pts.append((ps * b, d["frontier_bacc"][str(b)][str(ps)]))
    pts.sort()
    env, best = [], 0.0
    for bits, acc in pts:
        best = max(best, acc)
        env.append((bits, best))
    return env


def bits_needed(d, frac=FRAC):
    """Budget to reach `frac` of the panel frontier's OWN achievable plateau.

    Defined against the frontier's asymptote (its max over the swept budget), not
    the full-precision ceiling, because the quantized panels plateau slightly below
    the 5000-gene ceiling and we want the knee location, not the unreachable top.
    """
    env = achievable_frontier(d)
    plateau = env[-1][1]
    target = frac * plateau
    for bits, acc in env:
        if acc >= target:
            return bits, target, plateau
    return None, target, plateau


def main():
    rows = []
    for tgt, label, color, defensible in TARGETS:
        path = os.path.join(RESULTS, f"frontier_corrected_{tgt}.json")
        if not os.path.exists(path):
            RF.run("corrected", tgt)
        d = json.load(open(path))
        bn, target, plateau = bits_needed(d)
        rows.append(dict(target=tgt, label=label, color=color, defensible=defensible,
                         HY=d["HY_bits"], n_classes=d["n_classes"],
                         ceiling=d["ceiling"]["bacc"], plateau=plateau, bits_needed=bn,
                         n=d["n_samples"]))
        print(f"{label:16s} H(Y)={d['HY_bits']:.2f}  classes={d['n_classes']:2d}  "
              f"plateau bacc={plateau:.2f} (ceil {d['ceiling']['bacc']:.2f})  "
              f"bits-needed(90% plateau)={bn}")

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for r in rows:
        if r["bits_needed"] is None:
            continue
        mk = "o" if r["defensible"] else "s"
        ax.scatter(r["HY"], r["bits_needed"], s=140, color=r["color"],
                   marker=mk, zorder=3, edgecolor="black", linewidth=0.6)
        ax.annotate(f"{r['label']}\n{r['bits_needed']} bits",
                    (r["HY"], r["bits_needed"]), textcoords="offset points",
                    xytext=(10, -4), fontsize=9)
    # connect the two defensible points
    dd = [r for r in rows if r["defensible"] and r["bits_needed"]]
    if len(dd) >= 2:
        ax.plot([r["HY"] for r in dd], [r["bits_needed"] for r in dd],
                color="#888", ls="--", lw=1.2, zorder=1)
    ax.set_xlabel("label entropy  H(Y)  [bits]")
    ax.set_ylabel("bits-needed to reach 90% of plateau  (genes × bits/gene)")
    ax.set_title("Scaling: minimal measurement vs diagnostic granularity")
    ax.set_xlim(1.75, 4.55)
    ax.grid(alpha=0.25)
    ax.text(0.02, 0.98, "square = clusters (circular; expression-derived label)",
            transform=ax.transAxes, fontsize=8, va="top", color="#666")
    fig.tight_layout()
    out = os.path.join(RESULTS, "scaling.png")
    fig.savefig(out, dpi=150)
    json.dump(rows, open(os.path.join(RESULTS, "scaling.json"), "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
