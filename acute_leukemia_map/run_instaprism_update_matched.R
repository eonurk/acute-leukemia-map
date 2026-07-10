# InstaPrism run AS DESIGNED: initial estimate + the InstaPrism_update() step
# (the BayesPrism reference-update that our run skipped). Matched 16 samples only,
# so it returns fast. Saves both initial and updated theta for benchmarking.
suppressMessages({library(InstaPrism); library(Matrix)})

WD <- Sys.getenv("CORDES_NATIVE_WD",
  "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/cordes_native_ga2")
INST <- file.path(WD, "instaprism")
MATCHED_CSV <- Sys.getenv("MATCHED_CSV",
  "/Users/onur-lumc/Desktop/Antrophic-Hackaton/acute_leukemia_map/cordes_native_benchmark/sc_composition_cordes_native.csv")

matched_ids <- rownames(read.csv(MATCHED_CSV, row.names=1, check.names=FALSE))
genes <- readLines(file.path(INST, "ref_genes.txt"))
ref <- as.matrix(readMM(file.path(INST, "ref_counts.mtx"))); colnames(ref) <- genes
lab <- read.csv(file.path(INST, "ref_labels.csv"), stringsAsFactors=FALSE)
bulk <- as.matrix(readMM(file.path(INST, "bulk_counts.mtx"))); rownames(bulk) <- genes
colnames(bulk) <- readLines(file.path(INST, "bulk_samples.txt"))
bulk <- bulk[, intersect(matched_ids, colnames(bulk)), drop=FALSE]
cat("InstaPrism matched:", nrow(bulk), "genes x", ncol(bulk), "samples\n")

set.seed(1)
refPhi <- refPrepare(sc_Expr=t(ref), cell.type.labels=lab$cell.type, cell.state.labels=lab$cell.state)
res <- InstaPrism(bulk_Expr=bulk, refPhi_cs=refPhi, n.iter=100, n.core=4, verbose=FALSE)

theta_ini <- t(res@Post.ini.ct@theta)
write.csv(theta_ini, file.path(WD, "instaprism", "instaprism_theta_initial_matched.csv"))
cat("initial theta:", dim(theta_ini)[1], "x", dim(theta_ini)[2], "\n")

# updated reference step (key=NA -> update all cell types; no single malignant label)
upd <- InstaPrism_update(res, bulk_Expr=bulk, key=NA, n.iter=100, n.core=4)
cat("update slotNames:", paste(slotNames(upd), collapse=","), "\n")
theta_upd <- tryCatch(t(upd@theta), error=function(e) NULL)
if (is.null(theta_upd)) theta_upd <- tryCatch(t(merge_updated_theta(upd)), error=function(e) NULL)
if (is.null(theta_upd)) stop("could not extract updated theta")
write.csv(theta_upd, file.path(WD, "instaprism", "instaprism_theta_updated_matched.csv"))
cat("updated theta:", dim(theta_upd)[1], "x", dim(theta_upd)[2], "\n")
cat("DONE_INSTAPRISM_UPDATE_MATCHED\n")
