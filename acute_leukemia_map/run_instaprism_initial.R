# Initial InstaPrism/BayesPrism-style deconvolution without malignant-update.
suppressMessages({library(InstaPrism); library(Matrix)})
WD <- Sys.getenv("INSTAPRISM_WD", "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/instaprism_cordes")
OUT_FILE <- Sys.getenv("INSTAPRISM_OUT", "instaprism_theta_initial.csv")
setwd(WD)

genes <- readLines("ref_genes.txt")
ref <- as.matrix(readMM("ref_counts.mtx")); colnames(ref) <- genes
lab <- read.csv("ref_labels.csv", stringsAsFactors=FALSE)
bulk <- as.matrix(readMM("bulk_counts.mtx")); rownames(bulk) <- genes
colnames(bulk) <- readLines("bulk_samples.txt")

sc_gxc <- t(ref)
set.seed(1)
refPhi <- refPrepare(sc_Expr=sc_gxc, cell.type.labels=lab$cell.type,
                     cell.state.labels=lab$cell.state)
res <- InstaPrism(bulk_Expr=bulk, refPhi_cs=refPhi, n.iter=100, n.core=4,
                  verbose=TRUE)
theta <- tryCatch(t(res@theta), error=function(e) NULL)
if (is.null(theta)) theta <- tryCatch(t(res@Post.ini.ct@theta), error=function(e) NULL)
if (is.null(theta)) theta <- tryCatch(t(res@Post.init.ct@theta), error=function(e) NULL)
if (is.null(theta)) stop(paste("could not find theta; slots:", paste(slotNames(res), collapse=",")))
write.csv(theta, file=file.path(WD, OUT_FILE))
cat("saved", OUT_FILE, " dim:", dim(theta)[1], dim(theta)[2], "\n")
cat("DONE_INSTAPRISM_INITIAL\n")
