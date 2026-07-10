# Fast all-genes MuSiC on ONLY the 16 matched Leucegene samples -> answers the
# benchmark question in minutes without waiting on the full 1,714-sample run.
suppressMessages({library(MuSiC); library(Biobase); library(SingleCellExperiment); library(Matrix)})

WD <- Sys.getenv("CORDES_NATIVE_WD",
  "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/cordes_native_ga2")
INST <- file.path(WD, "instaprism")
MATCHED_CSV <- Sys.getenv("MATCHED_CSV",
  "/Users/onur-lumc/Desktop/Antrophic-Hackaton/acute_leukemia_map/cordes_native_benchmark/sc_composition_cordes_native.csv")
OUT_FILE <- file.path(WD, "music", "music_theta_allgenes_matched.csv")

matched <- read.csv(MATCHED_CSV, row.names=1, check.names=FALSE)
matched_ids <- rownames(matched)

genes <- readLines(file.path(INST, "ref_genes.txt"))
sc <- t(readMM(file.path(INST, "ref_counts.mtx"))); rownames(sc) <- genes
bulk <- as.matrix(readMM(file.path(INST, "bulk_counts.mtx"))); rownames(bulk) <- genes
colnames(bulk) <- readLines(file.path(INST, "bulk_samples.txt"))
bulk <- bulk[, intersect(matched_ids, colnames(bulk)), drop=FALSE]

meta <- read.csv(file.path(WD, "cordes_native_cells_labels.csv"), stringsAsFactors=FALSE)
stopifnot(nrow(meta) == ncol(sc))
colnames(sc) <- paste0("c", seq_len(ncol(sc))); rownames(meta) <- colnames(sc)
sc <- as.matrix(sc)
sce <- SingleCellExperiment(assays=list(counts=sc), colData=DataFrame(meta))

cat("matched all-genes MuSiC:", nrow(sc), "genes x", ncol(sc), "cells;", ncol(bulk), "matched bulk samples\n")
set.seed(1)
res <- music_prop(bulk.mtx=bulk, sc.sce=sce, clusters="cell.type", samples="sample",
                  markers=NULL, normalize=FALSE, verbose=FALSE, iter.max=1000)
write.csv(res$Est.prop.weighted, OUT_FILE)
cat("saved", OUT_FILE, " dim:", dim(res$Est.prop.weighted)[1], dim(res$Est.prop.weighted)[2], "\n")
cat("DONE_MUSIC_ALLGENES_MATCHED\n")
