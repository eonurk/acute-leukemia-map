# MuSiC tree-guided deconvolution: coarse lineage first, then fine states within.
suppressMessages({library(MuSiC); library(Biobase); library(SingleCellExperiment); library(Matrix)})
WD <- Sys.getenv("MUSIC_WD", "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/music")
setwd(WD)

scg  <- readLines("sc_genes.txt")
sc   <- as.matrix(readMM("sc_counts.mtx")); rownames(sc) <- scg          # genes x cells
meta <- read.csv("sc_meta.csv", stringsAsFactors=FALSE)
colnames(sc) <- paste0("c", seq_len(ncol(sc))); rownames(meta) <- colnames(sc)
sce  <- SingleCellExperiment(assays=list(counts=sc), colData=DataFrame(meta))

bulk <- as.matrix(readMM("bulk_counts.mtx")); rownames(bulk) <- readLines("bulk_genes.txt")
colnames(bulk) <- readLines("bulk_samples.txt")

gm <- read.csv("group_markers.csv", stringsAsFactors=FALSE)
group.markers <- split(gm$gene, gm$cluster)
clusters.type <- lapply(split(meta$cell.type, meta$group), unique)
cat("clusters:", paste(names(clusters.type), collapse=","), "\n")
for (k in names(clusters.type)) cat("  ", k, ":", length(clusters.type[[k]]), "types,",
                                    length(group.markers[[k]]), "markers\n")

set.seed(1)
res <- music_prop.cluster(bulk.mtx=bulk, sc.sce=sce, group.markers=group.markers,
                          groups="group", clusters="cell.type", samples="sample",
                          clusters.type=clusters.type, verbose=FALSE)
theta <- res$Est.prop.weighted.cluster
write.csv(theta, file.path(WD, "music_theta.csv"))
cat("saved music_theta.csv  dim:", dim(theta)[1], dim(theta)[2], "\n")
cat("DONE_MUSIC\n")
