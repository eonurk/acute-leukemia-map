"""Test NNLS on pseudobulk made from the matched Leucegene single-cell matrices.

This distinguishes a bulk/platform mismatch from a failure of the reference or
marker procedure: each specimen's pseudobulk and its cell census are derived
from the same QC-passing single cells.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.optimize import nnls

from sc_project_cordes_native import (
    SCRNA,
    build_markers,
    read_features_symbols,
    read_lines,
    type_cells,
)


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference_cordes_ga2_17state.npz"


def nnls_reference(sig: np.ndarray, rgenes: np.ndarray, states: list[str], sc_genes: set[str], per_state: int):
    shared = np.array(sorted(set(rgenes) & sc_genes))
    pos = {g: i for i, g in enumerate(rgenes)}
    rs = sig[[pos[g] for g in shared]]
    log_rs = np.log1p(rs)
    marker_idx: set[int] = set()
    for j in range(len(states)):
        specificity = log_rs[:, j] - np.delete(log_rs, j, axis=1).max(axis=1)
        marker_idx.update(np.argsort(specificity)[::-1][:per_state].tolist())
    markers = shared[sorted(marker_idx)]
    in_shared = {g: i for i, g in enumerate(shared)}
    rm = rs[[in_shared[g] for g in markers]]
    weight = 1.0 / np.sqrt(rm.mean(axis=1) + 1.0)
    return markers, rm * weight[:, None], weight


def ccc(x: np.ndarray, y: np.ndarray) -> float:
    den = x.var() + y.var() + (x.mean() - y.mean()) ** 2
    return float(2 * np.mean((x - x.mean()) * (y - y.mean())) / den) if den else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-state", type=int, default=200)
    ap.add_argument("--output-prefix", type=Path, default=HERE / "nnls_scpseudobulk_roundtrip")
    args = ap.parse_args()

    ref = np.load(REFERENCE, allow_pickle=True)
    sig = ref["sig"].astype(float)
    rgenes = np.array([str(g) for g in ref["genes"]])
    states = [str(s) for s in ref["celltypes"]]
    rows, truth_rows, pred_rows = [], {}, {}
    nnls_markers = nnls_rm = weight = None
    corr_markers = corr_ref = None

    for sample_dir in sorted(p for p in SCRNA.iterdir() if p.is_dir()):
        sample = "X" + sample_dir.name
        features = read_features_symbols(glob.glob(str(sample_dir / "features.tsv*"))[0])
        best = max(range(len(features)), key=lambda k: len(set(features[k]) & set(rgenes)))
        genes = features[best]
        if nnls_markers is None:
            nnls_markers, nnls_rm, weight = nnls_reference(sig, rgenes, states, set(genes), args.per_state)
            corr_markers, corr_ref = build_markers(sig, rgenes, set(genes))
        matrix = mmread(glob.glob(str(sample_dir / "matrix.mtx*"))[0]).tocsr()
        if matrix.shape[0] != len(genes):
            matrix = matrix.T

        labels, qc_idx, _, _, _ = type_cells(matrix, genes, corr_markers, corr_ref)
        truth = pd.Series(labels).value_counts(normalize=True).reindex(range(len(states)), fill_value=0.0).to_numpy()
        truth_rows[sample] = truth

        symbol_to_row: dict[str, int] = {}
        for i, gene in enumerate(genes):
            symbol_to_row.setdefault(str(gene), i)
        marker_rows = np.array([symbol_to_row[g] for g in nnls_markers])
        total_all_genes = float(np.asarray(matrix[:, qc_idx].sum()).squeeze())
        pseudo = np.asarray(matrix[marker_rows][:, qc_idx].sum(axis=1)).ravel() / total_all_genes * 1e4
        estimate, _ = nnls(nnls_rm, pseudo * weight)
        estimate /= estimate.sum() + 1e-12
        pred_rows[sample] = estimate
        pearson = np.corrcoef(truth, estimate)[0, 1] if truth.std() and estimate.std() else np.nan
        rows.append({"sample": sample, "pearson": pearson, "ccc": ccc(truth, estimate),
                     "rmse": float(np.sqrt(np.mean((truth - estimate) ** 2))),
                     "truth_thymic_mass": float(truth[[states.index("EarlyThymic"), states.index("LateThymic")]].sum()),
                     "pred_thymic_mass": float(estimate[[states.index("EarlyThymic"), states.index("LateThymic")]].sum())})

    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.output_prefix.with_name(args.output_prefix.name + "_metrics").with_suffix(".csv"), index=False)
    joined = pd.concat({"truth": pd.DataFrame(truth_rows, index=states).T,
                        "nnls_scpseudobulk": pd.DataFrame(pred_rows, index=states).T}, axis=1)
    joined.to_csv(args.output_prefix.with_name(args.output_prefix.name + "_composition").with_suffix(".csv"))
    print(f"per-state markers={args.per_state} total markers={len(nnls_markers)}")
    print(metrics.mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
