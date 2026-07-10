# R mirror of src/paths.py. Same environment variables, same defaults.
#
# Source it from any script at any depth:
#
#   .d <- dirname(normalizePath(sub("^--file=", "",
#           commandArgs(FALSE)[grep("^--file=", commandArgs(FALSE))][1])))
#   while (!file.exists(file.path(.d, "src", "paths.R")) && dirname(.d) != .d) .d <- dirname(.d)
#   source(file.path(.d, "src", "paths.R"))
#
# REPO_ROOT is found by walking up to the directory containing src/paths.R, so
# the scripts do not care what the working directory is.

local({
  d <- tryCatch({
    args <- commandArgs(FALSE)
    f <- sub("^--file=", "", args[grep("^--file=", args)][1])
    dirname(normalizePath(f))
  }, error = function(e) getwd())
  while (!dir.exists(file.path(d, ".git")) && dirname(d) != d) d <- dirname(d)
  assign("REPO_ROOT", d, envir = globalenv())
})

DATA_ROOT   <- Sys.getenv("AML_DATA_ROOT",   file.path(REPO_ROOT, "data", "external"))
BMM_WORK    <- Sys.getenv("AML_BMM_WORK",    file.path(DATA_ROOT, "bmm"))
SCATLAS     <- Sys.getenv("AML_SCATLAS",     file.path(DATA_ROOT, "scatlas"))
CLONETRACER <- Sys.getenv("AML_CLONETRACER", file.path(DATA_ROOT, "clonetracer"))

#' Return `path`, or stop with the environment variable to set.
require_path <- function(path, env = "AML_DATA_ROOT") {
  if (!file.exists(path)) {
    stop(sprintf(paste0("Required input not found: %s\n",
                        "Set $%s to the directory holding it (currently $%s=%s).\n",
                        "See the 'Data layout' section of README.md."),
                 path, env, env, Sys.getenv(env, "<unset>")), call. = FALSE)
  }
  path
}
