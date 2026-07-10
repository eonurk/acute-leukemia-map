# Initial InstaPrism/BayesPrism-style deconvolution without malignant-update.
suppressMessages({library(InstaPrism); library(Matrix)})
# resolve data roots via src/paths.R (walks up to the repo root)
.args <- commandArgs(FALSE); .self <- sub("^--file=", "", .args[grep("^--file=", .args)][1])
.d <- dirname(normalizePath(.self))
while (!file.exists(file.path(.d, "src", "paths.R")) && dirname(.d) != .d) .d <- dirname(.d)
source(file.path(.d, "src", "paths.R"))
WD <- Sys.getenv("INSTAPRISM_WD", file.path(BMM_WORK, "instaprism_cordes"))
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
