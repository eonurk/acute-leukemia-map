"""t-SNE of corrected counts, colored by the canonical molecular-lesion metadata.

Pipeline: log1p -> top-2000 variable genes -> standardize -> PCA(50) -> t-SNE(2).
Left panel : all samples by WHO tier-1 primary_entity.
Right panel: AML-MR samples by their defining lesion (rest grey) — does the blob
             resolve into localized molecular sub-entities?
Caches the embedding to results/tsne_coords.csv for reuse.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, lesions as L

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
COORDS = os.path.join(RESULTS, "tsne_coords.csv")


def embed():
    if os.path.exists(COORDS):
        return pd.read_csv(COORDS)
    X, genes, samples = D.load_counts("corrected")
    Xlog = np.log1p(X)
    top = np.argsort(Xlog.var(0))[::-1][:2000]
    Z = StandardScaler().fit_transform(Xlog[:, top])
    Z = PCA(n_components=50, random_state=0).fit_transform(Z)
    emb = TSNE(n_components=2, perplexity=30, init="pca",
               learning_rate="auto", random_state=0).fit_transform(Z)
    df = pd.DataFrame({"sample_id": samples, "x": emb[:, 0], "y": emb[:, 1]})
    df.to_csv(COORDS, index=False)
    return df


def mr_lesion_label(r):
    if r["mut_SRSF2"] == 1: return "SRSF2"
    if r["mut_SF3B1"] == 1: return "SF3B1"
    if r["mut_ASXL1"] == 1: return "ASXL1"
    if r.get("cyto_minus7_del7q") is True or r.get("cyto_minus7_del7q") == "True": return "-7/del(7q)"
    if r.get("cyto_del5q") is True or r.get("cyto_del5q") == "True": return "del(5q)"
    if r.get("cyto_complex") is True or r.get("cyto_complex") == "True": return "complex"
    if r["n_mdr_mut"] and r["n_mdr_mut"] > 0: return "other MDR mut"
    return "MR-NOS"


def main():
    df = embed()
    lab = L.load_labels()
    m = df.merge(lab, on="sample_id", how="left")

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 6.6))

    # --- left: primary entity ---
    ents = ["PML-RARA", "CBFB-MYH11", "RUNX1-RUNX1T1", "KMT2A", "NUP98",
            "DEK-NUP214", "BCR_ABL1", "GATA2, MECOM", "NPM1", "CEBPA",
            "AML-MR", "unclassified"]
    pal = dict(zip(ents, list(plt.cm.tab20.colors)[:len(ents)]))
    pal["unclassified"] = "#D9D9D9"
    for e in ents:
        s = m[m.primary_entity == e]
        axL.scatter(s.x, s.y, s=14, color=pal[e], label=f"{e} ({len(s)})",
                    alpha=0.85, linewidths=0)
    axL.set_title("t-SNE (corrected counts) — WHO tier-1 primary entity", fontsize=11)
    axL.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.5, framealpha=0.9)
    axL.set_xticks([]); axL.set_yticks([])

    # --- right: AML-MR by defining lesion ---
    mr = m[m.primary_entity == "AML-MR"].copy()
    mr["lesion"] = mr.apply(mr_lesion_label, axis=1)
    axR.scatter(m.x, m.y, s=10, color="#E8E8E8", alpha=0.7, linewidths=0)
    lesions_order = ["SRSF2", "SF3B1", "ASXL1", "-7/del(7q)", "del(5q)", "complex",
                     "other MDR mut", "MR-NOS"]
    lpal = dict(zip(lesions_order, ["#1f77b4", "#4c9be8", "#9467bd", "#d62728",
                    "#ff7f0e", "#8c564b", "#2ca02c", "#bbbbbb"]))
    for les in lesions_order:
        s = mr[mr.lesion == les]
        axR.scatter(s.x, s.y, s=20, color=lpal[les], label=f"{les} ({len(s)})",
                    alpha=0.9, linewidths=0.3, edgecolor="white")
    axR.set_title("Same embedding — AML-MR samples by defining lesion", fontsize=11)
    axR.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, framealpha=0.9)
    axR.set_xticks([]); axR.set_yticks([])

    fig.tight_layout()
    out = os.path.join(RESULTS, "tsne_lesions.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)
    print("cached embedding:", COORDS)


if __name__ == "__main__":
    main()
