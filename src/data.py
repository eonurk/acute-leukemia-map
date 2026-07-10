"""Data loading + label prep for the AML bits project.

Loads the batch-corrected bulk RNA-seq matrix (genes x samples), aligns it with
per-sample WHO-2022 / cluster / cohort metadata, and caches to a compact .npz so
repeat runs skip the 154 MB CSV parse.

Design decisions baked in here (see the review):
  * Non-diagnostic WHO buckets are dropped from the *classification* target.
    "Inconclusive", "AML, no RGA found", "AML, rare RGA" are absence-of-lesion or
    grab-bag categories, not diagnoses; keeping them is label noise.
  * cohort-of-origin (`study`) travels with every sample -> leave-one-cohort-out.
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AML = os.path.join(ROOT, "RNA-seq", "AML")
CACHE_DIR = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/52e41a1f-5ce5-4282-972e-49e3bcf3a83a/scratchpad"

# WHO_2022 values that are not diagnostic classes.
NON_DIAGNOSTIC = {"Inconclusive", "AML, no RGA found", "AML, rare RGA"}

# Classes defined by a fusion/rearrangement with a dominant transcriptional program.
# Used only to *report* fusion-driven ("cheap bits") vs the rest separately.
FUSION_CLASSES = {
    "PML-RARA", "CBFB-MYH11", "RUNX1-RUNX1T1", "KMT2A",
    "NUP98", "DEK-NUP214", "BCR_ABL1", "GATA2, MECOM",
}

# A defensible COARSE pooling of WHO-2022 into 4 clinically coherent groups, used
# to widen the label-entropy axis for the bits-vs-H(Y) scaling figure. Every group
# is well populated, so its estimates are tight (unlike the rare WHO classes).
COARSE_MAP = {
    "PML-RARA": "CBF/APL", "CBFB-MYH11": "CBF/APL", "RUNX1-RUNX1T1": "CBF/APL",
    "NPM1": "NPM1/CEBPA", "CEBPA_bZIP_indel": "NPM1/CEBPA",
    "KMT2A": "rearranged", "NUP98": "rearranged", "DEK-NUP214": "rearranged",
    "BCR_ABL1": "rearranged", "GATA2, MECOM": "rearranged",
    "AML-MRC": "MRC",
}


def _cache_path(matrix: str) -> str:
    return os.path.join(CACHE_DIR, f"aml_{matrix}.npz")


def load_counts(matrix: str = "corrected", rebuild: bool = False):
    """Return (X, genes, samples) where X is samples x genes (int32).

    matrix in {"corrected", "uncorrected"}.
    """
    cache = _cache_path(matrix)
    if os.path.exists(cache) and not rebuild:
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["genes"], z["samples"]

    csv = os.path.join(AML, "counts", f"{matrix}_counts.csv")
    # genes are rows, samples are columns; first column is the gene id (unnamed).
    df = pd.read_csv(csv, index_col=0)
    genes = df.index.to_numpy().astype(str)
    samples = df.columns.to_numpy().astype(str)
    X = df.to_numpy(dtype=np.float32).T  # -> samples x genes
    X = np.ascontiguousarray(X)
    np.savez_compressed(cache, X=X, genes=genes, samples=samples)
    return X, genes, samples


def load_meta() -> pd.DataFrame:
    m = pd.read_csv(os.path.join(AML, "meta.csv"))
    return m.set_index("sample_id")


def shared_genes(mat_a="corrected", mat_b="uncorrected"):
    """Intersection of gene ids between two matrices (order = mat_a order)."""
    _, ga, _ = load_counts(mat_a)
    _, gb, _ = load_counts(mat_b)
    sb = set(gb.tolist())
    return np.array([g for g in ga if g in sb])


def load_dataset(matrix: str = "corrected", target: str = "WHO_2022",
                 drop_non_diagnostic: bool = True, rebuild: bool = False,
                 genes_keep=None):
    """Aligned modelling matrix.

    Returns a dict with:
      X        : samples x genes float32 (order matches `samples`)
      genes    : gene ids
      samples  : sample ids
      y        : target label per sample (str)
      cohort   : study/cohort per sample (str) -> LOCO grouping
      is_fusion: bool per class membership in FUSION_CLASSES (only for WHO_2022)
    """
    X, genes, samples = load_counts(matrix, rebuild=rebuild)
    if genes_keep is not None:
        keep_g = np.isin(genes, np.asarray(genes_keep))
        # preserve genes_keep order for reproducible panels across matrices
        pos = {g: i for i, g in enumerate(genes)}
        order = [pos[g] for g in genes_keep if g in pos]
        X = X[:, order]
        genes = genes[order]
    meta = load_meta()

    # keep only samples present in both, in matrix order
    keep_mask = np.array([s in meta.index for s in samples])
    X, samples = X[keep_mask], samples[keep_mask]
    meta = meta.loc[samples]

    cohort = meta["study"].astype(str).to_numpy()

    if target == "coarse":
        # derive from WHO-2022, keep only samples with a defined coarse group
        who = meta["WHO_2022"].astype(str).to_numpy()
        y = np.array([COARSE_MAP.get(w, "") for w in who])
        keep = y != ""
        X, samples, y, cohort = X[keep], samples[keep], y[keep], cohort[keep]
    else:
        y = meta[target].astype(str).to_numpy()
        if drop_non_diagnostic and target == "WHO_2022":
            keep = ~np.isin(y, list(NON_DIAGNOSTIC))
            X, samples, y, cohort = X[keep], samples[keep], y[keep], cohort[keep]

    is_fusion = np.isin(y, list(FUSION_CLASSES)) if target == "WHO_2022" else None
    return dict(X=X, genes=genes, samples=samples, y=y, cohort=cohort,
                is_fusion=is_fusion, target=target, matrix=matrix)


if __name__ == "__main__":
    import sys
    from collections import Counter
    mat = sys.argv[1] if len(sys.argv) > 1 else "corrected"
    d = load_dataset(mat, rebuild="--rebuild" in sys.argv)
    print(f"matrix={mat}  X={d['X'].shape}  genes={len(d['genes'])}")
    print(f"classes ({len(set(d['y']))}):")
    for k, v in Counter(d["y"]).most_common():
        tag = " [fusion]" if k in FUSION_CLASSES else ""
        print(f"  {v:5d}  {k}{tag}")
    print("cohorts:", dict(Counter(d["cohort"])))
