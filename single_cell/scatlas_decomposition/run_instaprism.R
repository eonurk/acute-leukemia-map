# BayesPrism (InstaPrism implementation) deconvolution of AMLmap bulk with scAtlas reference.
suppressMessages({library(InstaPrism); library(Matrix)})
SP="/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/8dbabb0a-d0da-41f1-bbbf-5123254173f3/scratchpad/scatlas"
setwd(SP)

ref <- as.matrix(readMM("ref_counts.mtx"))          # cells x genes
genes <- readLines("ref_genes.txt")
lab <- read.csv("ref_labels.csv", stringsAsFactors=FALSE)
colnames(ref) <- genes
bulk <- as.matrix(readMM("bulk_counts.mtx"))        # genes x samples
rownames(bulk) <- genes
samples <- readLines("bulk_samples.txt"); colnames(bulk) <- samples

# BayesPrism expects: sc reference genes x cells ; bulk genes x samples
sc_gxc <- t(ref)                                    # genes x cells
cat("ref genes x cells:", dim(sc_gxc)[1], dim(sc_gxc)[2], "| bulk:", dim(bulk)[1], dim(bulk)[2], "\n")
cat("cell types:", length(unique(lab$cell.type)), " cell states:", length(unique(lab$cell.state)), "\n")

set.seed(1)
refPhi <- refPrepare(sc_Expr=sc_gxc,
                     cell.type.labels=lab$cell.type,
                     cell.state.labels=lab$cell.state)
res <- InstaPrism(bulk_Expr=bulk, refPhi_cs=refPhi,
                  n.iter=100, n.core=4, verbose=TRUE)

theta <- t(res@Post.ini.ct@theta)                    # samples x cell types (fractions)
write.csv(theta, file=file.path(SP,"bayesprism_theta.csv"))
cat("saved bayesprism_theta.csv  dim:", dim(theta)[1], dim(theta)[2], "\n")
saveRDS(res, file=file.path(SP,"instaprism_res.rds"))
cat("DONE_INSTAPRISM\n")
