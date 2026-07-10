"""Append local St. Jude T-ALL feature-count samples to the composition map.

The current AML+ALL map includes only the GSE227832 RNA-seq subset, which has
19 T-ALL samples.  This script adds local St. Jude diagnosis T-ALL featureCounts
files from RNA-seq/ALL/StJude/SAMPLE_INFO.txt.

Inputs:
  - acute_leukemia_map/composition.csv
  - acute_leukemia_map/reference_merged_fine.npz  (SYMBOL genes)
  - RNA-seq/ALL/StJude/SAMPLE_INFO.txt
  - RNA-seq/ALL/StJude/*.feature-counts.txt

Outputs:
  - acute_leukemia_map/composition_stjude_tall.csv
  - acute_leukemia_map/composition.csv  (appended, unless --no-overwrite)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
import annotations as A

PER_TYPE = 200


def cp10k(counts: np.ndarray) -> np.ndarray:
    return counts / np.maximum(counts.sum(1, keepdims=True), 1e-9) * 1e4


def choose_tall_files(stjude_dir: Path) -> pd.DataFrame:
    info = pd.read_csv(stjude_dir / "SAMPLE_INFO.txt", sep="\t")
    info["basename"] = info["file_path"].str.split("/").str[-1]
    info["path"] = info["basename"].map(lambda b: stjude_dir / b)
    info = info[info["path"].map(Path.exists)].copy()

    is_tall = info["sj_diseases"].astype(str).str.contains("TALL", na=False)
    tall = info[is_tall & info["sample_type"].eq("Diagnosis")].drop_duplicates("basename").copy()

    # One diagnosis sample per subject. Prefer total RNA libraries and D1 samples;
    # otherwise keep a deterministic highest-file-size choice.
    lib_rank = {"Total": 0, "PolyA": 1, "Not Available": 2}
    tall["_lib_rank"] = tall["attr_library_selection_protocol"].map(lib_rank).fillna(3)
    tall["_d_rank"] = np.where(tall["sample_name"].astype(str).str.endswith("_D1"), 0, 1)
    tall["_file_size_num"] = pd.to_numeric(tall["file_size"], errors="coerce").fillna(0)
    tall = tall.sort_values(
        ["subject_name", "_lib_rank", "_d_rank", "_file_size_num", "sample_name"],
        ascending=[True, True, True, False, True],
    )
    return tall.drop_duplicates("subject_name").reset_index(drop=True)


def read_counts(path: Path) -> pd.Series:
    df = pd.read_csv(path, sep="\t", header=None, names=["gene", "count"])
    df = df[~df["gene"].astype(str).str.startswith("__")]
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0.0)
    return df.groupby("gene", sort=False)["count"].sum()


def marker_genes(sig: np.ndarray, genes: np.ndarray, celltypes: list[str], count_genes: set[str]) -> list[str]:
    shared = np.array(sorted(set(genes) & count_genes))
    rpos = {g: i for i, g in enumerate(genes)}
    Rs = sig[[rpos[g] for g in shared]]
    logR = np.log1p(Rs)
    keep = set()
    for j in range(len(celltypes)):
        spec = logR[:, j] - np.delete(logR, j, axis=1).max(1)
        keep.update(np.argsort(spec)[::-1][:PER_TYPE].tolist())
    return shared[sorted(keep)].tolist()


def deconvolve_stjude_tall(stjude_dir: Path, ref_path: Path) -> pd.DataFrame:
    selected = choose_tall_files(stjude_dir)
    ref = np.load(ref_path, allow_pickle=True)
    sig = ref["sig"].astype(float)
    genes = np.array([str(g) for g in ref["genes"]])
    celltypes = [str(c) for c in ref["celltypes"]]
    if set(celltypes) != set(A.CELL_STATE_ORDER):
        raise ValueError(f"{ref_path.name} does not match the canonical 35-state ontology")

    counts = {r.sample_name: read_counts(Path(r.path)) for r in selected.itertuples()}
    count_genes = set().union(*(set(s.index) for s in counts.values()))
    markers = marker_genes(sig, genes, celltypes, count_genes)

    rpos = {g: i for i, g in enumerate(genes)}
    Rm = sig[[rpos[g] for g in markers]]
    B = np.vstack([counts[s].reindex(markers, fill_value=0.0).to_numpy(float) for s in selected["sample_name"]])
    B = cp10k(B)

    w_g = 1.0 / np.sqrt(Rm.mean(1) + 1.0)
    Rm = Rm * w_g[:, None]
    B = B * w_g[None, :]

    W = np.zeros((len(selected), len(celltypes)))
    for i in range(len(selected)):
        w, _ = nnls(Rm, B[i])
        W[i] = w / (w.sum() + 1e-9)

    out = pd.DataFrame(W, index=selected["sample_name"].astype(str), columns=celltypes)
    out = out[A.CELL_STATE_ORDER]
    out.insert(0, "stjude_biomarkers", selected["attr_subtype_biomarkers"].astype(str).to_numpy())
    out.insert(0, "stjude_subject", selected["subject_name"].astype(str).to_numpy())
    out.insert(0, "stjude_tall_subtype", selected["sj_diseases"].astype(str).to_numpy())
    out.insert(0, "source", "StJude")
    out.insert(0, "aberration", "T-ALL")
    out.insert(0, "lineage", "ALL")
    out.index.name = "sample"
    A.validate_composition(out)
    print(
        f"St. Jude T-ALL: selected {len(out)} diagnosis samples "
        f"from {selected['subject_name'].nunique()} subjects; markers={len(markers)}"
    )
    print(selected["sj_diseases"].value_counts().to_string())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stjude-dir", default=str(ROOT / "RNA-seq" / "ALL" / "StJude"))
    ap.add_argument("--composition", default=str(HERE / "composition.csv"))
    ap.add_argument("--ref", default=str(HERE / os.environ.get("REF", "reference_merged_fine.npz")))
    ap.add_argument("--no-overwrite", action="store_true")
    args = ap.parse_args()

    stjude = deconvolve_stjude_tall(Path(args.stjude_dir), Path(args.ref))
    stjude.to_csv(HERE / "composition_stjude_tall.csv")

    comp_path = Path(args.composition)
    comp = pd.read_csv(comp_path, index_col=0)
    A.validate_composition(comp)

    # Make reruns idempotent by replacing any previous St. Jude append.
    if "source" in comp.columns:
        comp = comp[comp["source"].fillna("") != "StJude"].copy()
    else:
        comp.insert(0, "source", "")

    merged = pd.concat([comp, stjude], axis=0, sort=False)
    A.validate_composition(merged)
    out = HERE / "composition_with_stjude_tall.csv"
    merged.to_csv(out)
    print(f"wrote {out}  ({len(merged)} samples; T-ALL n={(merged['aberration'] == 'T-ALL').sum()})")

    if not args.no_overwrite:
        merged.to_csv(comp_path)
        print(f"updated {comp_path}")


if __name__ == "__main__":
    main()
