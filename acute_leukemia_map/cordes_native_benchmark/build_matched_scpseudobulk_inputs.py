"""Create matched Leucegene scRNA pseudobulks for the 27-state method benchmark.

The pseudobulk is the sum of QC-passing cells in each specimen.  It is supplied
to MuSiC and InstaPrism using their existing 27-state reference inputs, while
NNLS is computed with the identical 20-marker panel.  The target composition is
the per-cell projected census already written by ``sc_project_cordes_native``.
"""
from __future__ import annotations

import glob
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
from scipy.io import mmread
from scipy.optimize import nnls

from sc_project_cordes_native import SCRNA, build_markers, read_features_symbols, type_cells


import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import WORK_ROOT  # noqa: E402

HERE = Path(__file__).resolve().parent
REF = HERE / "reference_cordes_native.npz"
SOURCE = WORK_ROOT / "cordes_ga2_27state_m20"
OUT = WORK_ROOT / "leucegene_scpseudobulk_27state_m20"


def main() -> None:
    ref = np.load(REF, allow_pickle=True)
    sig = ref["sig"].astype(float)
    rgenes = np.asarray(ref["genes"]).astype(str)
    states = [str(s) for s in ref["celltypes"]]
    samples, profiles = [], {}
    markers = profile = None

    for sample_dir in sorted(p for p in SCRNA.iterdir() if p.is_dir()):
        sample = "X" + sample_dir.name
        cols = read_features_symbols(glob.glob(str(sample_dir / "features.tsv*"))[0])
        best = max(range(len(cols)), key=lambda k: len(set(cols[k]) & set(rgenes)))
        genes = np.asarray(cols[best]).astype(str)
        matrix = mmread(glob.glob(str(sample_dir / "matrix.mtx*"))[0]).tocsr()
        if matrix.shape[0] != len(genes):
            matrix = matrix.T.tocsr()
        if markers is None:
            markers, profile = build_markers(sig, rgenes, set(genes))
        _, qc_idx, _, _, _ = type_cells(matrix, genes, markers, profile)
        values = np.asarray(matrix[:, qc_idx].sum(axis=1)).ravel()
        profiles[sample] = pd.Series(values, index=genes).groupby(level=0).sum()
        samples.append(sample)

    counts = pd.DataFrame(profiles).fillna(0.0)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("music", "instaprism"):
        shutil.copytree(SOURCE / name, OUT / name, dirs_exist_ok=True)

    music = OUT / "music"
    music_genes = music.joinpath("bulk_marker_genes.txt").read_text().splitlines()
    # Rewrite pseudo bulk in exactly the reference gene order expected by MuSiC.
    pseudo_music = counts.reindex(music_genes, fill_value=0.0)[samples].to_numpy(np.int64)
    sio.mmwrite(music / "bulk_counts_markers.mtx", sp.csr_matrix(pseudo_music))
    (music / "bulk_samples.txt").write_text("\n".join(samples) + "\n")

    inst = OUT / "instaprism"
    inst_genes = inst.joinpath("ref_genes.txt").read_text().splitlines()
    pseudo_inst = counts.reindex(inst_genes, fill_value=0.0)[samples].to_numpy(np.int64)
    sio.mmwrite(inst / "bulk_counts.mtx", sp.csr_matrix(pseudo_inst))
    (inst / "bulk_samples.txt").write_text("\n".join(samples) + "\n")

    # NNLS: same top-20 marker panel and raw-count CP10k convention as the bulk run.
    gene_to_ref = {g: i for i, g in enumerate(rgenes)}
    rm = sig[[gene_to_ref[g] for g in music_genes]]
    weight = 1.0 / np.sqrt(rm.mean(axis=1) + 1.0)
    total = counts.sum(axis=0).reindex(samples).to_numpy(float)
    B = pseudo_music.T / total[:, None] * 1e4
    W = np.zeros((len(samples), len(states)))
    for i, b in enumerate(B):
        w, _ = nnls(rm * weight[:, None], b * weight)
        W[i] = w / (w.sum() + 1e-12)
    pd.DataFrame(W, index=samples, columns=states).to_csv(OUT / "nnls_scpseudobulk.csv")
    print(f"wrote pseudobulks: samples={len(samples)} genes={counts.shape[0]} markers={len(music_genes)}")


if __name__ == "__main__":
    main()
