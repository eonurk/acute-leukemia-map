"""Export MuSiC and InstaPrism inputs for the Cordes-native GA2 ontology."""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import BMM_WORK  # noqa: E402

HERE = Path(__file__).resolve().parent
MAP = HERE.parent
ROOT = MAP.parent
CORDES = ROOT / "external" / "Cordes_GSE195812" / "Cordes_integrated_plain.rds"
OUT = Path(os.environ.get(
    "CORDES_NATIVE_WD",
    str(BMM_WORK / "cordes_native_ga2"),
))
PER_STATE = int(os.environ.get("CORDES_NATIVE_PER_STATE", "150"))
MARKERS_PER_STATE = int(os.environ.get("CORDES_NATIVE_MARKERS_PER_STATE", "20"))

sys.path.insert(0, str(MAP))
from bulk_matrix import load_expanded_symbol_counts  # noqa: E402


R_SCRIPT = r"""
suppressPackageStartupMessages({library(Matrix)})
args <- commandArgs(trailingOnly=TRUE)
rds <- args[[1]]
outdir <- args[[2]]
per_state <- as.integer(args[[3]])
merge_ga2 <- as.logical(args[[4]])
set.seed(1)
obj <- readRDS(rds)
counts <- obj@assays$RNA@counts
meta <- obj@meta.data
ann <- as.character(meta[["Global Annotations 2"]])
map <- c(
  "Classical monocytes"="ClassicalMono",
  "Non-classical monocytes"="NonClassicalMono",
  "Erythroid Cells"="Erythroid",
  "Pre-B cells"="PreB",
  "Pro-B cells"="ProB",
  "Immature B cells"="ImmatureB",
  "Mature B cells"="MatureB",
  "Plasma cells"="Plasma",
  "NK Cells"="NK",
  "T cells"="BMT",
  "Eo/B/Mast"="EoBasoMast"
)
lab <- ifelse(ann %in% names(map), unname(map[ann]), ann)
lab <- gsub("[^A-Za-z0-9_+-]", "_", lab)
if (merge_ga2) {
  merge_map <- c(
    "HSC"="Progenitor", "MPP"="Progenitor",
    "LMPP"="Progenitor", "CLP"="Progenitor",
    "DN1"="EarlyThymic", "DN2"="EarlyThymic", "DN3"="EarlyThymic",
    "ISP"="EarlyThymic", "DP_CD3min"="EarlyThymic",
    "DP_CD3plus"="LateThymic", "CD4"="LateThymic", "CD8"="LateThymic",
    "ImmatureB"="MatureB", "MatureB"="MatureB"
  )
  lab <- ifelse(lab %in% names(merge_map), unname(merge_map[lab]), lab)
}
drop <- lab %in% c("Stromal", "Unassigned", "Unclear") | is.na(lab)
labels <- sort(unique(lab[!drop]))
keep <- integer(0)
for (nm in labels) {
  idx <- which(lab == nm)
  idx <- sample(idx, min(per_state, length(idx)))
  keep <- c(keep, idx)
  cat(nm, "selected", length(idx), "\n")
}
keep <- sort(keep)
x <- t(counts[, keep, drop=FALSE])
dir.create(outdir, recursive=TRUE, showWarnings=FALSE)
Matrix::writeMM(x, file.path(outdir, "cordes_native_cells_counts.mtx"))
writeLines(rownames(counts), file.path(outdir, "cordes_native_cells_genes.txt"))
write.csv(data.frame(
  cell=colnames(counts)[keep],
  cell.type=lab[keep],
  cell.state=lab[keep],
  sample=as.character(meta$subjects[keep]),
  tissue=as.character(meta$tissue[keep]),
  source="Cordes_GA2"
), file.path(outdir, "cordes_native_cells_labels.csv"), row.names=FALSE, quote=FALSE)
"""


def clean_genes(genes: np.ndarray) -> np.ndarray:
    bad_prefix = ("RPL", "RPS", "MRPL", "MRPS", "MT-")
    bad = {"MALAT1", "XIST", "RPS4Y1", "DDX3Y", "KDM5D", "UTY", "TSIX"}
    return np.array([g for g in genes if not g.startswith(bad_prefix) and g not in bad])


def ensure_cells(out: Path, merge_ga2: bool) -> tuple[sp.csr_matrix, np.ndarray, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    counts = out / "cordes_native_cells_counts.mtx"
    genes = out / "cordes_native_cells_genes.txt"
    labels = out / "cordes_native_cells_labels.csv"
    if not (counts.exists() and genes.exists() and labels.exists()):
        if not CORDES.exists():
            raise FileNotFoundError(f"missing Cordes RDS: {CORDES}")
        subprocess.run(["Rscript", "-e", R_SCRIPT, str(CORDES), str(out), str(PER_STATE),
                        str(merge_ga2).upper()], check=True)
    mat = sio.mmread(counts).tocsr()
    gene_names = np.array([x.strip() for x in genes.read_text().splitlines()])
    meta = pd.read_csv(labels)
    return mat, gene_names, meta


def marker_genes(ref_sig: np.ndarray, ref_genes: np.ndarray, states: list[str], bulk_genes: set[str]) -> list[str]:
    shared = np.array(sorted(set(ref_genes) & bulk_genes))
    pos = {g: i for i, g in enumerate(ref_genes)}
    rs = ref_sig[[pos[g] for g in shared]]
    logr = np.log1p(rs)
    markers: set[str] = set()
    for j in range(len(states)):
        spec = logr[:, j] - np.delete(logr, j, axis=1).max(1)
        n = 0
        for k in np.argsort(spec)[::-1]:
            markers.add(str(shared[k]))
            n += 1
            if n >= MARKERS_PER_STATE:
                break
    return sorted(markers)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export raw-count MuSiC and InstaPrism inputs.")
    ap.add_argument("--reference", type=Path, default=HERE / "reference_cordes_native.npz")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    ap.add_argument("--merge-ga2", action="store_true")
    ap.add_argument("--keep-all-markers", action="store_true",
                    help="Retain the exact top-N markers, including technical genes, for controlled ablations.")
    ap.add_argument("--instaprism-marker-only", action="store_true",
                    help="Restrict InstaPrism to the same marker panel as MuSiC.")
    args = ap.parse_args()

    cell_counts, cell_genes, labels = ensure_cells(args.output_dir, args.merge_ga2)  # cells x genes
    counts = load_expanded_symbol_counts()
    ref = np.load(args.reference, allow_pickle=True)
    ref_sig = ref["sig"].astype(float)
    ref_genes = np.array([str(g) for g in ref["genes"]])
    states = [str(s) for s in ref["celltypes"]]

    markers = marker_genes(ref_sig, ref_genes, states, set(counts.index))
    markers = [g for g in markers if g in set(cell_genes) and g in set(counts.index)]
    if not args.keep_all_markers:
        markers = list(clean_genes(np.array(markers)))
    if len(markers) < 50:
        raise RuntimeError(f"too few markers: {len(markers)}")

    cell_pos = {g: i for i, g in enumerate(cell_genes)}
    marker_cell_idx = [cell_pos[g] for g in markers]
    x_marker = cell_counts[:, marker_cell_idx].T.tocsr()  # genes x cells
    b_marker = sp.csr_matrix(counts.loc[markers].to_numpy(float))

    music = args.output_dir / "music"
    music.mkdir(exist_ok=True)
    sio.mmwrite(music / "sc_counts_markers.mtx", x_marker)
    sio.mmwrite(music / "bulk_counts_markers.mtx", b_marker)
    (music / "sc_marker_genes.txt").write_text("\n".join(markers) + "\n")
    (music / "bulk_marker_genes.txt").write_text("\n".join(markers) + "\n")
    (music / "fine_markers.txt").write_text("\n".join(markers) + "\n")
    (music / "bulk_samples.txt").write_text("\n".join(map(str, counts.columns)) + "\n")
    labels[["cell.type", "sample"]].to_csv(music / "sc_meta.csv", index=False)

    inst = args.output_dir / "instaprism"
    inst.mkdir(exist_ok=True)
    shared = np.asarray(markers) if args.instaprism_marker_only else \
        clean_genes(np.array(sorted(set(cell_genes) & set(counts.index))))
    cell_pos = {g: i for i, g in enumerate(cell_genes)}
    x_inst = cell_counts[:, [cell_pos[g] for g in shared]].tocsr()  # cells x genes
    b_inst = sp.csr_matrix(counts.loc[shared].to_numpy(float))
    sio.mmwrite(inst / "ref_counts.mtx", x_inst)
    sio.mmwrite(inst / "bulk_counts.mtx", b_inst)
    (inst / "ref_genes.txt").write_text("\n".join(shared) + "\n")
    (inst / "bulk_samples.txt").write_text("\n".join(map(str, counts.columns)) + "\n")
    labels[["cell.state", "cell.type"]].to_csv(inst / "ref_labels.csv", index=False)

    print(f"wrote Cordes-native method inputs to {args.output_dir}")
    print(f"  states={labels['cell.type'].nunique()} cells={len(labels)} markers={len(markers)}")
    print(f"  music={music}")
    print(f"  instaprism={inst}")


if __name__ == "__main__":
    main()
