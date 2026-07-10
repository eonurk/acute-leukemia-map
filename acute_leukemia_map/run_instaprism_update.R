# BayesPrism tumor-mode: initial InstaPrism + malignant-update (per-sample reference refine).
suppressMessages({library(InstaPrism); library(Matrix)})
WD <- Sys.getenv("INSTAPRISM_WD", "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/instaprism_merged")
setwd(WD)

genes <- readLines("ref_genes.txt")
ref <- as.matrix(readMM("ref_counts.mtx")); colnames(ref) <- genes
lab  <- read.csv("ref_labels.csv", stringsAsFactors=FALSE)
bulk <- as.matrix(readMM("bulk_counts.mtx")); rownames(bulk) <- genes
colnames(bulk) <- readLines("bulk_samples.txt")

sc_gxc <- t(ref)
set.seed(1)
refPhi <- refPrepare(sc_Expr=sc_gxc, cell.type.labels=lab$cell.type, cell.state.labels=lab$cell.state)
res <- InstaPrism(bulk_Expr=bulk, refPhi_cs=refPhi, n.iter=100, n.core=4, verbose=TRUE)
cat("initial done\n")

# malignant-update: refine all cell-type profiles per sample to fit the tumor bulk (key=NA:
# no single malignant reference type; leukemic blasts learned per sample).
upd <- InstaPrism_update(res, bulk_Expr=bulk, key=NA, n.iter=100, n.core=4,
                         cell.types.to.update="all")
cat("update done; slots:", paste(slotNames(upd), collapse=","), "\n")
theta_u <- tryCatch(t(upd@theta), error=function(e) NULL)
if (is.null(theta_u)) theta_u <- t(upd@Post.updated.ct@theta)
write.csv(theta_u, file=file.path(WD, "instaprism_theta_updated.csv"))
cat("saved instaprism_theta_updated.csv  dim:", dim(theta_u)[1], dim(theta_u)[2], "\n")
cat("DONE_UPDATE\n")
