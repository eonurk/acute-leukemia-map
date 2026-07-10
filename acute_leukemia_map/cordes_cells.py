"""Helpers for exporting Cordes integrated BM/thymus early-T cells."""
from __future__ import annotations

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
CORDES_DIR = ROOT / "external" / "Cordes_GSE195812"
CORDES_RDS = CORDES_DIR / "Cordes_integrated_plain.rds"
COUNTS = CORDES_DIR / "cordes_tdev_cells_counts.mtx"
GENES = CORDES_DIR / "cordes_tdev_cells_genes.txt"
LABELS = CORDES_DIR / "cordes_tdev_cells_labels.csv"

R_SCRIPT = r"""
suppressPackageStartupMessages({
  library(Matrix)
})
args <- commandArgs(trailingOnly=TRUE)
rds <- args[[1]]
mtx <- args[[2]]
genes <- args[[3]]
labels <- args[[4]]
per_state <- as.integer(args[[5]])
set.seed(1)
obj <- readRDS(rds)
counts <- obj@assays$RNA@counts
meta <- obj@meta.data
ann <- as.character(meta[["Final Annotations"]])
state <- rep(NA_character_, length(ann))
state[ann == "DN1"] <- "ETP-T"
state[ann %in% c("DN2", "DN3")] <- "DN-T"
state[ann %in% c("DP_CD3min", "DP_CD3plus")] <- "DP-T"
keep <- integer(0)
for (s in c("ETP-T", "DN-T", "DP-T")) {
  idx <- which(state == s)
  if (length(idx) < 100) stop(paste("too few cells for", s, length(idx)))
  idx <- sample(idx, min(per_state, length(idx)))
  keep <- c(keep, idx)
  cat(s, "selected", length(idx), "\n")
}
keep <- sort(keep)
x <- t(counts[, keep, drop=FALSE])
Matrix::writeMM(x, mtx)
writeLines(rownames(counts), genes)
write.csv(data.frame(cell=colnames(counts)[keep], cell.type=state[keep], cell.state=state[keep],
                     sample=as.character(meta$subjects[keep]), source="Cordes"),
          labels, row.names=FALSE, quote=FALSE)
"""


def ensure_cordes_tdev_cells(per_state: int = 600) -> None:
    if COUNTS.exists() and GENES.exists() and LABELS.exists():
        return
    if not CORDES_RDS.exists():
        raise FileNotFoundError(f"missing Cordes RDS: {CORDES_RDS}")
    CORDES_DIR.mkdir(exist_ok=True)
    subprocess.run(
        ["Rscript", "-e", R_SCRIPT, str(CORDES_RDS), str(COUNTS), str(GENES), str(LABELS), str(per_state)],
        check=True,
    )
