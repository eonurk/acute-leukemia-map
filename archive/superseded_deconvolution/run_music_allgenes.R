# Proper MuSiC deconvolution: ALL shared genes, markers=NULL.
#
# MuSiC's cross-subject variance weighting IS its marker selection -- it is meant
# to run on the whole shared transcriptome, not a pre-picked panel. The earlier
# run_music_plain.R passed a 538-gene NNLS-specificity panel (markers=...), which
# strips out the mechanism that distinguishes MuSiC from weighted-NNLS. This runs
# it as designed and writes music_theta_allgenes.csv for re-benchmarking.
suppressMessages({library(MuSiC); library(Biobase); library(SingleCellExperiment); library(Matrix)})

WD <- Sys.getenv("CORDES_NATIVE_WD",
  "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/cordes_native_ga2")
INST <- file.path(WD, "instaprism")
OUT_FILE <- file.path(WD, "music", "music_theta_allgenes.csv")

genes <- readLines(file.path(INST, "ref_genes.txt"))
sc <- t(readMM(file.path(INST, "ref_counts.mtx")))          # cells x genes -> genes x cells
rownames(sc) <- genes
bulk <- as.matrix(readMM(file.path(INST, "bulk_counts.mtx"))) # genes x samples
rownames(bulk) <- genes
colnames(bulk) <- readLines(file.path(INST, "bulk_samples.txt"))

meta <- read.csv(file.path(WD, "cordes_native_cells_labels.csv"), stringsAsFactors=FALSE)
stopifnot(nrow(meta) == ncol(sc))
colnames(sc) <- paste0("c", seq_len(ncol(sc)))
rownames(meta) <- colnames(sc)
sc <- as.matrix(sc)

sce <- SingleCellExperiment(assays=list(counts=sc), colData=DataFrame(meta))
cat("all-genes MuSiC input:", nrow(sc), "genes x", ncol(sc), "cells;",
    nrow(bulk), "bulk genes x", ncol(bulk), "samples\n")
cat("cell types:", length(unique(meta$cell.type)),
    "| donors:", length(unique(meta$sample)), "\n")

set.seed(1)
res <- music_prop(bulk.mtx=bulk, sc.sce=sce,
                  clusters="cell.type", samples="sample",
                  markers=NULL, normalize=FALSE, verbose=FALSE, iter.max=1000)
write.csv(res$Est.prop.weighted, OUT_FILE)
cat("saved", OUT_FILE, " dim:", dim(res$Est.prop.weighted)[1], dim(res$Est.prop.weighted)[2], "\n")
cat("DONE_MUSIC_ALLGENES\n")
