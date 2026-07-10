"""Build an independent-cell synthetic 27-state deconvolution benchmark.

For every Cordes state, 150 cells form the reference and disjoint cells form
known 1,000-cell synthetic mixtures.  This ranks methods without bulk-platform
effects or reference-cell reuse.
"""
from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
from scipy.optimize import nnls


import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from paths import WORK_ROOT  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORDES = ROOT / "external" / "Cordes_GSE195812" / "Cordes_integrated_plain.rds"
OUT = WORK_ROOT / "cordes_heldout_synthetic_27"
N_REF, N_MIX, CELLS_PER_MIX, MARKERS_PER_STATE = 150, 48, 1000, 20

R_SCRIPT = r"""
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly=TRUE)
rds <- args[[1]]; out <- args[[2]]
n_ref <- as.integer(args[[3]]); n_mix <- as.integer(args[[4]]); n_cells <- as.integer(args[[5]])
set.seed(17)
obj <- readRDS(rds); counts <- obj@assays$RNA@counts; meta <- obj@meta.data
ann <- as.character(meta[["Global Annotations 2"]])
map <- c("Classical monocytes"="ClassicalMono", "Non-classical monocytes"="NonClassicalMono",
         "Erythroid Cells"="Erythroid", "Pre-B cells"="PreB", "Pro-B cells"="ProB",
         "Immature B cells"="ImmatureB", "Mature B cells"="MatureB", "Plasma cells"="Plasma",
         "NK Cells"="NK", "T cells"="BMT", "Eo/B/Mast"="EoBasoMast")
lab <- ifelse(ann %in% names(map), unname(map[ann]), ann)
lab <- gsub("[^A-Za-z0-9_+-]", "_", lab)
ok <- !(lab %in% c("Stromal", "Unassigned", "Unclear") | is.na(lab))
states <- sort(unique(lab[ok]))
ref_idx <- integer(0); test_pool <- list()
for (st in states) {
  ii <- which(lab == st)
  ri <- sample(ii, n_ref)
  ref_idx <- c(ref_idx, ri); test_pool[[st]] <- setdiff(ii, ri)
}
dir.create(out, recursive=TRUE, showWarnings=FALSE)
ref_idx <- sort(ref_idx)
Matrix::writeMM(t(counts[, ref_idx, drop=FALSE]), file.path(out, "ref_cells_counts.mtx"))
writeLines(rownames(counts), file.path(out, "genes.txt"))
write.csv(data.frame(cell.type=lab[ref_idx], cell.state=lab[ref_idx],
                     sample=as.character(meta$subjects[ref_idx])),
          file.path(out, "ref_cells_labels.csv"), row.names=FALSE, quote=FALSE)
cols <- vector("list", n_mix); truth <- matrix(0, nrow=n_mix, ncol=length(states),
                                                 dimnames=list(paste0("mix_", seq_len(n_mix)), states))
for (m in seq_len(n_mix)) {
  w <- rexp(length(states)); w <- w / sum(w)
  n <- as.vector(rmultinom(1, n_cells, w)); truth[m, ] <- n / n_cells
  idx <- unlist(Map(function(st, k) sample(test_pool[[st]], k, replace=TRUE), states, n))
  cols[[m]] <- Matrix::rowSums(counts[, idx, drop=FALSE])
}
bulk <- Matrix::Matrix(do.call(cbind, cols), sparse=TRUE)
Matrix::writeMM(bulk, file.path(out, "bulk_counts.mtx"))
writeLines(rownames(truth), file.path(out, "bulk_samples.txt"))
write.csv(truth, file.path(out, "truth.csv"), quote=FALSE)
"""


def clean_genes(genes: np.ndarray) -> np.ndarray:
    prefixes = ("RPL", "RPS", "MRPL", "MRPS", "MT-")
    bad = {"MALAT1", "XIST", "RPS4Y1", "DDX3Y", "KDM5D", "UTY", "TSIX"}
    return np.array([g for g in genes if not g.startswith(prefixes) and g not in bad])


def main() -> None:
    if not OUT.exists():
        subprocess.run(["Rscript", "-e", R_SCRIPT, str(CORDES), str(OUT), str(N_REF),
                        str(N_MIX), str(CELLS_PER_MIX)], check=True)
    cells = sio.mmread(OUT / "ref_cells_counts.mtx").tocsr()
    genes = np.array((OUT / "genes.txt").read_text().splitlines())
    labels = pd.read_csv(OUT / "ref_cells_labels.csv")
    bulk = sio.mmread(OUT / "bulk_counts.mtx").tocsr()  # genes x mixtures
    samples = (OUT / "bulk_samples.txt").read_text().splitlines()
    states = sorted(labels["cell.type"].unique())

    sig = np.zeros((len(genes), len(states)), dtype=np.float32)
    for j, state in enumerate(states):
        v = np.asarray(cells[labels["cell.type"].eq(state).to_numpy()].sum(axis=0)).ravel()
        sig[:, j] = v / v.sum() * 1e4
    np.savez_compressed(OUT / "reference.npz", sig=sig, genes=genes, celltypes=np.array(states))

    log_sig = np.log1p(sig)
    marker_idx: set[int] = set()
    for j in range(len(states)):
        d = log_sig[:, j] - np.delete(log_sig, j, axis=1).max(axis=1)
        marker_idx.update(np.argsort(d)[::-1][:MARKERS_PER_STATE].tolist())
    marker_idx = np.array(sorted(marker_idx))
    marker_genes = genes[marker_idx]

    music = OUT / "music"; music.mkdir(exist_ok=True)
    sio.mmwrite(music / "sc_counts_markers.mtx", cells[:, marker_idx].T)
    sio.mmwrite(music / "bulk_counts_markers.mtx", bulk[marker_idx])
    (music / "sc_marker_genes.txt").write_text("\n".join(marker_genes) + "\n")
    (music / "bulk_marker_genes.txt").write_text("\n".join(marker_genes) + "\n")
    (music / "fine_markers.txt").write_text("\n".join(marker_genes) + "\n")
    (music / "bulk_samples.txt").write_text("\n".join(samples) + "\n")
    labels[["cell.type", "sample"]].to_csv(music / "sc_meta.csv", index=False)

    inst = OUT / "instaprism"; inst.mkdir(exist_ok=True)
    use = clean_genes(genes)
    pos = {g: i for i, g in enumerate(genes)}
    use_idx = np.array([pos[g] for g in use])
    sio.mmwrite(inst / "ref_counts.mtx", cells[:, use_idx])
    sio.mmwrite(inst / "bulk_counts.mtx", bulk[use_idx])
    (inst / "ref_genes.txt").write_text("\n".join(use) + "\n")
    (inst / "bulk_samples.txt").write_text("\n".join(samples) + "\n")
    labels[["cell.state", "cell.type"]].to_csv(inst / "ref_labels.csv", index=False)

    # NNLS on the same marker matrix and CP10k convention.
    rm = sig[marker_idx]
    weight = 1.0 / np.sqrt(rm.mean(axis=1) + 1.0)
    total = np.asarray(bulk.sum(axis=0)).ravel()
    B = bulk[marker_idx].toarray().T / total[:, None] * 1e4
    W = np.zeros((len(samples), len(states)))
    for i, b in enumerate(B):
        w, _ = nnls(rm * weight[:, None], b * weight)
        W[i] = w / w.sum()
    pd.DataFrame(W, index=samples, columns=states).to_csv(OUT / "nnls_theta.csv")
    print(f"built synthetic benchmark: ref={cells.shape[0]} cells, mixtures={len(samples)}, states={len(states)}, markers={len(marker_idx)}")


if __name__ == "__main__":
    main()
