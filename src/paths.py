"""Single source of truth for where large, un-versioned inputs live.

Scripts must not hardcode absolute paths.  The heavy inputs (BoneMarrowMap,
the AML scAtlas, CloneTracer) are far too large to track in git, so their
location is a property of the *machine*, not of the code.  Resolve them here.

Each root is read from an environment variable, falling back to a directory
under ``$AML_DATA_ROOT`` (default: ``<repo>/data/external``).  Point the env
vars at wherever the data actually is::

    export AML_DATA_ROOT=/Volumes/scratch/aml
    # or override a single root:
    export AML_BMM_WORK=/some/where/bmm

Use :func:`require` rather than touching the constants directly, so a missing
input fails immediately with an actionable message instead of a bare
``FileNotFoundError`` several frames deep.

Historical note: these roots previously pointed at per-session scratchpad
directories under ``/private/tmp``.  Those are purged by the OS, which made
every script that referenced them unreproducible.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Base for every heavy input; individual roots may override it.
DATA_ROOT = Path(os.environ.get("AML_DATA_ROOT", REPO_ROOT / "data" / "external"))


def _root(env_var: str, default_subdir: str) -> Path:
    return Path(os.environ.get(env_var, DATA_ROOT / default_subdir))


#: BoneMarrowMap working dir: bmm.h5ad plus the per-method deconvolution runs
#: (instaprism_*/, music_*/, merged_native/, cordes_native_ga2/).
BMM_WORK = _root("AML_BMM_WORK", "bmm")

#: AML single-cell atlas: aml_scatlas.h5ad, ens2sym.parquet.
SCATLAS = _root("AML_SCATLAS", "scatlas")

#: CloneTracer genotyped single cells (Beneyto-Calabuig et al.).
CLONETRACER = _root("AML_CLONETRACER", "clonetracer")

#: Where R deconvolution runs stage their matrices. Safe to regenerate.
WORK_ROOT = Path(os.environ.get("AML_WORK_ROOT", DATA_ROOT / "work"))

#: Memoised bulk matrices (``aml_*.npz``). Safe to delete; rebuilt on demand.
CACHE = Path(os.environ.get("AML_CACHE", DATA_ROOT / "cache"))

#: Bulk count matrices, kept in-tree but git-ignored (see .gitignore).
RNASEQ = Path(os.environ.get("AML_RNASEQ", REPO_ROOT / "RNA-seq"))

#: GoT-Splice SF3B1 raw 10x matrices and per-cell genotypes.
GOT_SF3B1 = Path(os.environ.get("AML_GOT_SF3B1", RNASEQ / "ALL" / "GoT_SF3B1"))

_ENV_FOR = {
    BMM_WORK: "AML_BMM_WORK",
    SCATLAS: "AML_SCATLAS",
    CLONETRACER: "AML_CLONETRACER",
    WORK_ROOT: "AML_WORK_ROOT",
    CACHE: "AML_CACHE",
    RNASEQ: "AML_RNASEQ",
    GOT_SF3B1: "AML_GOT_SF3B1",
}


def require(path: Path, *, hint: str = "") -> Path:
    """Return ``path``, or raise with the env var to set and why it matters."""
    if path.exists():
        return path

    root = next((r for r in _ENV_FOR if path == r or r in path.parents), None)
    env = _ENV_FOR[root] if root is not None else "AML_DATA_ROOT"
    lines = [
        f"Required input not found: {path}",
        f"Set ${env} to the directory holding it (currently ${env}={os.environ.get(env, '<unset>')}).",
    ]
    if hint:
        lines.append(hint)
    lines.append("See the 'Data layout' section of README.md.")
    raise FileNotFoundError("\n".join(lines))
