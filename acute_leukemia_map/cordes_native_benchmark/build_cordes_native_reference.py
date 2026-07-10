"""Build a Cordes-native integrated BM+thymus reference.

Cell identities come from the Cordes integrated Seurat object's
`Global Annotations 2`; expression signatures are raw RNA count pseudobulks.
This is intentionally separate from the canonical 35-state BMM map.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORDES = ROOT / "external" / "Cordes_GSE195812" / "Cordes_integrated_plain.rds"
PSEUDOBULK = HERE / "cordes_native_pseudobulk.csv"
OUT = HERE / "reference_cordes_native.npz"

R_SCRIPT = r"""
suppressPackageStartupMessages({library(Matrix)})
args <- commandArgs(trailingOnly=TRUE)
rds <- args[[1]]
out <- args[[2]]
annotation_column <- args[[3]]
merge_ga2 <- as.logical(args[[4]])
obj <- readRDS(rds)
counts <- obj@assays$RNA@counts
meta <- obj@meta.data
if (!(annotation_column %in% colnames(meta))) {
  stop(paste("missing metadata column:", annotation_column))
}
ann <- as.character(meta[[annotation_column]])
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
lab <- if (annotation_column == "Global Annotations 2") {
  ifelse(ann %in% names(map), unname(map[ann]), ann)
} else {
  ann
}
lab <- gsub("[^A-Za-z0-9_+-]", "_", lab)
if (merge_ga2) {
  if (annotation_column != "Global Annotations 2") {
    stop("--merge-ga2 requires Global Annotations 2")
  }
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
keep_labels <- sort(setdiff(unique(lab), c("Stromal", "Unassigned", "Unclear", NA)))
sig <- matrix(0, nrow=nrow(counts), ncol=length(keep_labels),
              dimnames=list(rownames(counts), keep_labels))
for (nm in keep_labels) {
  idx <- which(lab == nm)
  if (length(idx) < 50) next
  v <- Matrix::rowSums(counts[, idx, drop=FALSE])
  sig[, nm] <- as.numeric(v) / sum(v) * 1e4
  cat(nm, "n_cells", length(idx), "library", sum(v), "\n")
}
sig <- sig[, colSums(sig) > 0, drop=FALSE]
write.csv(sig, out, quote=FALSE)
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a raw-count Cordes pseudobulk reference.")
    ap.add_argument("--annotation-column", default="Global Annotations 2")
    ap.add_argument("--merge-ga2", action="store_true",
                    help="Apply the pre-specified HSPC, lymphoid-progenitor, B, and thymic merges.")
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--pseudobulk-output", type=Path, default=None)
    args = ap.parse_args()
    pseudobulk = args.pseudobulk_output or args.output.with_suffix(".csv")

    HERE.mkdir(exist_ok=True)
    if not pseudobulk.exists():
        if not CORDES.exists():
            raise FileNotFoundError(f"missing Cordes RDS: {CORDES}")
        subprocess.run(["Rscript", "-e", R_SCRIPT, str(CORDES), str(pseudobulk),
                        args.annotation_column, str(args.merge_ga2).upper()], check=True)
    sig = pd.read_csv(pseudobulk, index_col=0)
    sig.index = sig.index.astype(str)
    sig = sig[~sig.index.duplicated()]
    np.savez_compressed(
        args.output,
        sig=sig.to_numpy(np.float32),
        genes=sig.index.to_numpy(str),
        celltypes=sig.columns.to_numpy(str),
    )
    print(f"saved {args.output}  {sig.shape[0]} genes x {sig.shape[1]} states "
          f"from {args.annotation_column!r}")
    print(", ".join(sig.columns))


if __name__ == "__main__":
    main()
