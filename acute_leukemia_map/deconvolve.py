"""Step 2: place every acute-leukemia bulk sample on the shared differentiation axis.

Deconvolve all 1,564 bulk samples (1,236 AML + 328 ALL) against the ONE normal-hematopoiesis
reference with NNLS on marker genes -> a cell-state composition per sample.
Same reference, same genes, same method for AML and ALL -> directly comparable.

Aberration labels: AML = molecular primary_entity (src/lesions.py); ALL = GSE227832 subtype.

Default reference: reference_merged_fine.npz, the canonical 35-state ontology in
src/annotations.py.  Override with REF=... only for exploratory checks.

Outputs acute_leukemia_map/composition.csv
(sample, lineage, aberration, 35 canonical cell-state fractions).
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import nnls
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from paths import SCATLAS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import annotations as A
import lesions as L

COMBINED = os.path.join(ROOT, "RNA-seq", "combined_with_ALL_counts.csv")
ALLMETA = os.path.join(ROOT, "RNA-seq", "ALL", "GSE227832_metadata.xlsx")
PER_TYPE = 200          # specificity markers per cell type (union -> ~2000-2600 markers)


def cp10k(counts):                                   # samples x genes -> linear CP10k
    return counts / counts.sum(1, keepdims=True) * 1e4


def main():
    refname = os.environ.get("REF", "reference_merged_fine.npz")
    ref = np.load(os.path.join(HERE, refname), allow_pickle=True)
    sig, rgenes, cts = ref["sig"], np.array([str(g) for g in ref["genes"]]), [str(c) for c in ref["celltypes"]]
    canonical_ref = set(cts) == set(A.CELL_STATE_ORDER)
    if refname in {"reference_merged_fine.npz", "reference_integrated_fine.npz"} and not canonical_ref:
        raise ValueError(f"{refname} celltypes do not match src.annotations.CELL_STATE_ORDER")
    # map SYMBOL references (BMM/thymus) -> Ensembl to match the bulk matrix
    if not rgenes[0].startswith("ENSG"):
        import anndata as ad
        SC = str(SCATLAS)
        ens = np.array([g.split(".")[0] for g in ad.read_h5ad(SC + "/aml_scatlas.h5ad", backed="r").var_names])
        symb = np.load(SC + "/pb_symbols.npy", allow_pickle=True).astype(str)
        sym2ens = {}
        for e, s in zip(ens, symb):
            sym2ens.setdefault(s, e)
        keep = [i for i, g in enumerate(rgenes) if g in sym2ens]
        sig, rgenes = sig[keep], np.array([sym2ens[rgenes[i]] for i in keep])
        _, uniq = np.unique(rgenes, return_index=True)         # drop dup ensembl
        sig, rgenes = sig[uniq], rgenes[uniq]
    print(f"reference: {refname}  ({sig.shape[1]} states, {sig.shape[0]} genes in Ensembl)")

    print("loading combined counts ...")
    df = pd.read_csv(COMBINED, index_col=0)
    df.index = [g.split(".")[0] for g in df.index]
    samples = df.columns.to_numpy()

    # shared genes; markers = PER-CELL-TYPE specificity genes (resolve within myeloid, not
    # just myeloid-vs-lymphoid). For each type take genes most enriched vs the best other type.
    shared = np.array(sorted(set(df.index) & set(rgenes)))
    rpos = {g: i for i, g in enumerate(rgenes)}
    Rs = sig[[rpos[g] for g in shared]]                          # shared x celltypes (linear)
    logR = np.log1p(Rs)
    keep = set()
    for j in range(len(cts)):
        spec = logR[:, j] - np.delete(logR, j, axis=1).max(1)    # enrichment over best other type
        keep.update(np.argsort(spec)[::-1][:PER_TYPE].tolist())
    markers = shared[sorted(keep)]
    mrpos = {g: i for i, g in enumerate(shared)}
    Rm = Rs[[mrpos[g] for g in markers]]                         # markers x celltypes (CP10k)
    B = cp10k(df.loc[markers].to_numpy(dtype=float).T)           # samples x markers (CP10k)
    # gentle per-gene weight: 1/(mean across ref types) caps housekeeping; markers are
    # reference-expressed so no near-zero blow-up (that broke the max-scaling version).
    w_g = 1.0 / np.sqrt(Rm.mean(1) + 1.0)
    Rm = Rm * w_g[:, None]; B = B * w_g[None, :]
    print(f"samples={len(samples)} markers={len(markers)} celltypes={len(cts)}")

    W = np.zeros((len(samples), len(cts)))
    for i in range(len(samples)):
        w, _ = nnls(Rm, B[i])
        W[i] = w / (w.sum() + 1e-9)
    comp = pd.DataFrame(W, index=samples, columns=cts)
    if canonical_ref:
        comp = comp[A.CELL_STATE_ORDER]

    # ---- labels ----
    lab = L.load_labels().set_index("sample_id")
    aml_ab = lab["primary_entity"].astype(str)
    allx = pd.read_excel(ALLMETA).set_index("public_id")["Subtype at ALL diagnosis"].astype(str)
    lineage, aberr = [], []
    for s in samples:
        if s.startswith("ALL_") or s.startswith("KSALL"):
            lineage.append("ALL"); aberr.append(allx.get(s, "ALL_other"))
        else:
            lineage.append("AML"); aberr.append(aml_ab.get(s, "AML_other"))
    comp.insert(0, "aberration", aberr); comp.insert(0, "lineage", lineage)
    comp.index.name = "sample"
    if canonical_ref:
        A.validate_composition(comp)
    out = Path(os.environ.get("OUT_COMPOSITION", str(Path(HERE) / "composition.csv")))
    out.parent.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out)
    print(f"saved {out}")

    # sanity check: a few aberrations' dominant cell types
    print("\nsanity — mean composition, dominant 3 cell types per aberration:")
    for ab in ["NPM1", "PML-RARA", "CBFB-MYH11", "KMT2A", "ETV6::RUNX1", "T-ALL",
               "BCR::ABL1", "TCF3::PBX1", "HeH"]:
        sub = comp[comp.aberration == ab]
        if len(sub) < 3:
            continue
        m = sub[cts].mean().sort_values(ascending=False)
        top = ", ".join(f"{c.split(' cell')[0]}={m[c]:.0%}" for c in m.index[:3])
        print(f"  {ab:14s} (n={len(sub):4d})  {top}")


if __name__ == "__main__":
    main()
