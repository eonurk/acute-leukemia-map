# Plain MuSiC deconvolution.  By default this uses a marker subset, because
# MuSiC falls back to every shared gene when markers=NULL.
suppressMessages({library(MuSiC); library(Biobase); library(SingleCellExperiment); library(Matrix)})
# resolve data roots via src/paths.R (walks up to the repo root)
.args <- commandArgs(FALSE); .self <- sub("^--file=", "", .args[grep("^--file=", .args)][1])
.d <- dirname(normalizePath(.self))
while (!file.exists(file.path(.d, "src", "paths.R")) && dirname(.d) != .d) .d <- dirname(.d)
source(file.path(.d, "src", "paths.R"))
WD <- Sys.getenv("MUSIC_WD", file.path(BMM_WORK, "music_cordes"))
OUT_FILE <- Sys.getenv("MUSIC_OUT", "music_theta_plain.csv")
MARKER_FILE <- Sys.getenv("MUSIC_MARKERS", "fine_markers.txt")
SAMPLE_LIMIT <- as.integer(Sys.getenv("MUSIC_SAMPLE_LIMIT", "0"))
ITER_MAX <- as.integer(Sys.getenv("MUSIC_ITER_MAX", "1000"))
setwd(WD)

MARKER_SC <- "sc_counts_markers.mtx"
MARKER_BULK <- "bulk_counts_markers.mtx"
MARKER_SC_GENES <- "sc_marker_genes.txt"
MARKER_BULK_GENES <- "bulk_marker_genes.txt"

if (file.exists(MARKER_FILE) && file.exists(MARKER_SC) && file.exists(MARKER_BULK) &&
    file.exists(MARKER_SC_GENES) && file.exists(MARKER_BULK_GENES)) {
  scg <- readLines(MARKER_SC_GENES)
  sc <- readMM(MARKER_SC); rownames(sc) <- scg
  bulk <- readMM(MARKER_BULK); rownames(bulk) <- readLines(MARKER_BULK_GENES)
  markers <- unique(readLines(MARKER_FILE))
  markers <- intersect(markers, intersect(rownames(sc), rownames(bulk)))
  cat("using prefiltered marker matrices with", length(markers), "shared markers\n")
} else {
  scg  <- readLines("sc_genes.txt")
  sc   <- readMM("sc_counts.mtx"); rownames(sc) <- scg
  bulk <- readMM("bulk_counts.mtx"); rownames(bulk) <- readLines("bulk_genes.txt")
  markers <- NULL
}
meta <- read.csv("sc_meta.csv", stringsAsFactors=FALSE)
colnames(sc) <- paste0("c", seq_len(ncol(sc))); rownames(meta) <- colnames(sc)

colnames(bulk) <- readLines("bulk_samples.txt")
if (SAMPLE_LIMIT > 0 && SAMPLE_LIMIT < ncol(bulk)) {
  bulk <- bulk[, seq_len(SAMPLE_LIMIT), drop=FALSE]
  cat("using first", SAMPLE_LIMIT, "bulk samples for timing/debug\n")
}

if (is.null(markers) && file.exists(MARKER_FILE)) {
  markers <- unique(readLines(MARKER_FILE))
  markers <- intersect(markers, intersect(rownames(sc), rownames(bulk)))
  if (length(markers) < 50) stop(paste("too few usable MuSiC markers:", length(markers)))
  sc <- sc[markers, , drop=FALSE]
  bulk <- bulk[markers, , drop=FALSE]
  cat("using marker file", MARKER_FILE, "with", length(markers), "shared markers\n")
}

sc <- as.matrix(sc)
bulk <- as.matrix(bulk)
sce  <- SingleCellExperiment(assays=list(counts=sc), colData=DataFrame(meta))

cat("plain MuSiC input:", nrow(sc), "genes x", ncol(sc), "cells;",
    nrow(bulk), "bulk genes x", ncol(bulk), "samples\n")
cat("cell types:", length(unique(meta$cell.type)),
    "| donors:", length(unique(meta$sample)), "\n")

set.seed(1)
res <- music_prop(bulk.mtx=bulk, sc.sce=sce,
                  clusters="cell.type", samples="sample",
                  markers=markers,
                  normalize=FALSE, verbose=FALSE, iter.max=ITER_MAX)
theta <- res$Est.prop.weighted
write.csv(theta, file.path(WD, OUT_FILE))
cat("saved", OUT_FILE, " dim:", dim(theta)[1], dim(theta)[2], "\n")
cat("DONE_MUSIC_PLAIN\n")
