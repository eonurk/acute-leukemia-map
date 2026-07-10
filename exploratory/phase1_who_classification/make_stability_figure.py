"""Figure: is the selection shaky? Accuracy is method-robust; identity is not."""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    d = json.load(open(os.path.join(RESULTS, "selection_stability.json")))
    t3 = d["test3"]
    order = ["mRMR (current)", "L1-logistic", "random-informative",
             "univariate MI", "random-any (floor)"]
    labels = ["mRMR\n(de-redundant)", "L1-logistic\n(de-redundant)",
              "random from\ntop-600 pool", "univariate MI\n(redundant)", "random\n(any gene)"]
    plain = [t3[k]["plain"] for k in order]
    bal = [t3[k]["balanced"] for k in order]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.bar(x - 0.2, plain, 0.38, label="plain accuracy", color="#4C72B0")
    ax.bar(x + 0.2, bal, 0.38, label="balanced accuracy", color="#DD8452")
    for xi, (p, b) in enumerate(zip(plain, bal)):
        ax.text(xi - 0.2, p + 0.01, f"{p:.2f}", ha="center", fontsize=8.5)
        ax.text(xi + 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=8.5)
    ax.axhline(t3["mRMR (current)"]["plain"], ls=":", color="#888", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("LOCO accuracy (25 genes @ 2 bits)")
    ax.set_ylim(0, 1.0)
    ax.set_title("Selection is method-robust where it counts\n"
                 "mRMR ≈ L1 (two different principled methods tie); de-redundancy is what matters",
                 fontsize=11)
    ax.legend(loc="upper right")
    # annotate the two takeaways
    ax.annotate("two independent methods\nagree within noise",
                (0.5, 0.90), fontsize=8.5, ha="center", color="#333",
                xytext=(0.5, 0.955), textcoords=ax.get_xaxis_transform())
    fig.tight_layout()
    out = os.path.join(RESULTS, "selection_stability.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
