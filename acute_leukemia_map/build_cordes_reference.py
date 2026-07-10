"""Build a BMM + Cordes integrated BM/thymus reference.

Cordes et al. GSE195812 provides an integrated Seurat object:
  HCACD34BM_MantonBM_CordesThymus_integrated.rds

We use the Cordes RNA counts and final annotations to derive thymic T-development
signatures, then combine those with the BMM fine reference for all non-thymus
hematopoietic states.  This avoids using the Park thymus atlas as the early-T
source.

Output:
  acute_leukemia_map/reference_cordes_fine.npz
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORDES = ROOT / "external" / "Cordes_GSE195812" / "Cordes_integrated_plain.rds"
PSEUDOBULK = ROOT / "external" / "Cordes_GSE195812" / "cordes_tdev_pseudobulk.csv"
OUT = HERE / "reference_cordes_fine.npz"

R_SCRIPT = r"""
suppressPackageStartupMessages({
  library(Matrix)
})
args <- commandArgs(trailingOnly=TRUE)
rds <- args[[1]]
out <- args[[2]]
obj <- readRDS(rds)
counts <- obj@assays$RNA@counts
meta <- obj@meta.data
ann <- as.character(meta[["Final Annotations"]])
groups <- list(
  `ETP-T` = which(ann == "DN1"),
  `DN-T` = which(ann %in% c("DN2", "DN3")),
  `DP-T` = which(ann %in% c("DP_CD3min", "DP_CD3plus"))
)
sig <- matrix(0, nrow=nrow(counts), ncol=length(groups),
              dimnames=list(rownames(counts), names(groups)))
for (nm in names(groups)) {
  idx <- groups[[nm]]
  if (length(idx) < 100) stop(paste("too few cells for", nm, length(idx)))
  v <- Matrix::rowSums(counts[, idx, drop=FALSE])
  sig[, nm] <- as.numeric(v) / sum(v) * 1e4
  cat(nm, "n_cells", length(idx), "library", sum(v), "\n")
}
write.csv(sig, out, quote=FALSE)
"""


def extract_cordes_pseudobulk() -> None:
    if PSEUDOBULK.exists():
        return
    if not CORDES.exists():
        raise FileNotFoundError(f"missing Cordes RDS: {CORDES}")
    cmd = ["Rscript", "-e", R_SCRIPT, str(CORDES), str(PSEUDOBULK)]
    subprocess.run(cmd, check=True)


def uniq_first(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seen = {}
    keep = []
    for i, value in enumerate(values):
        if value not in seen:
            seen[value] = i
            keep.append(i)
    keep = np.array(keep)
    return keep, values[keep]


def main() -> None:
    extract_cordes_pseudobulk()

    bmm = np.load(HERE / "reference_bmm_fine.npz", allow_pickle=True)
    bkeep, bgenes = uniq_first(np.array([str(g) for g in bmm["genes"]]))
    bsig = bmm["sig"][bkeep].astype(float)
    bstates = [str(x) for x in bmm["celltypes"]]

    cordes = pd.read_csv(PSEUDOBULK, index_col=0)
    cordes.index = cordes.index.astype(str)
    cordes = cordes[~cordes.index.duplicated()]
    tstates = ["DN-T", "DP-T", "ETP-T"]

    shared = np.array(sorted(set(bgenes) & set(cordes.index)))
    bp = {g: i for i, g in enumerate(bgenes)}
    sig = np.column_stack([bsig[[bp[g] for g in shared]], cordes.loc[shared, tstates].to_numpy(float)])
    states = bstates + tstates

    np.savez_compressed(OUT, sig=sig.astype(np.float32), genes=shared, celltypes=np.array(states))
    print(f"saved {OUT}  {sig.shape} ({len(bstates)} BMM + {len(tstates)} Cordes thymus states)")
    print("Cordes pseudobulk column sums:", cordes[tstates].sum().round(3).to_dict())


if __name__ == "__main__":
    main()
