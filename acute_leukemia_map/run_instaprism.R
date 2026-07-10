# InstaPrism (BayesPrism) deconvolution: acute-leukemia bulk vs BoneMarrowMap reference.
suppressMessages({library(InstaPrism); library(Matrix)})
WD <- Sys.getenv("INSTAPRISM_WD", "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/instaprism_merged")
setwd(WD)

genes <- readLines("ref_genes.txt")
ref <- as.matrix(readMM("ref_counts.mtx")); colnames(ref) <- genes   # cells x genes
lab  <- read.csv("ref_labels.csv", stringsAsFactors=FALSE)
bulk <- as.matrix(readMM("bulk_counts.mtx")); rownames(bulk) <- genes # genes x samples
colnames(bulk) <- readLines("bulk_samples.txt")

sc_gxc <- t(ref)                                                      # genes x cells
cat("ref genes x cells:", dim(sc_gxc)[1], dim(sc_gxc)[2], "| bulk:", dim(bulk)[1], dim(bulk)[2], "\n")
cat("cell.type:", length(unique(lab$cell.type)), " cell.state:", length(unique(lab$cell.state)), "\n")

set.seed(1)
refPhi <- refPrepare(sc_Expr=sc_gxc, cell.type.labels=lab$cell.type, cell.state.labels=lab$cell.state)
res <- InstaPrism(bulk_Expr=bulk, refPhi_cs=refPhi, n.iter=100, n.core=4, verbose=TRUE)

theta <- t(res@Post.ini.ct@theta)                                    # samples x cell.type
write.csv(theta, file=file.path(WD, "instaprism_theta.csv"))
cat("saved instaprism_theta.csv  dim:", dim(theta)[1], dim(theta)[2], "\n")
cat("DONE_INSTAPRISM\n")
