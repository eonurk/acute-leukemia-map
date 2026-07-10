"""Check whether each Leucegene bulk sample matches its named scRNA pseudobulk.

For every one of the 16 scRNA specimens, this ranks all 16 matched bulk samples
by expression correlation.  A genuine match should rank near the top; this is a
necessary prerequisite for interpreting the composition benchmark.
"""
from __future__ import annotations

import glob
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
MAP = HERE.parent
ROOT = MAP.parent
sys.path.insert(0, str(MAP))
from bulk_matrix import load_expanded_symbol_counts  # noqa: E402
from sc_project_cordes_native import SCRNA, read_features_symbols, type_cells  # noqa: E402


def log_cp10k(x: pd.DataFrame) -> pd.DataFrame:
    return np.log1p(x.div(x.sum(axis=0), axis=1) * 1e4)


def main() -> None:
    bulk = load_expanded_symbol_counts()
    bulk_symbols = set(bulk.index.astype(str))
    ref = np.load(HERE / "reference_cordes_ga2_17state.npz", allow_pickle=True)
    rgenes = np.array([str(g) for g in ref["genes"]])
    sig = ref["sig"].astype(float)
    states = [str(s) for s in ref["celltypes"]]

    sc = {}
    for sample_dir in sorted(p for p in SCRNA.iterdir() if p.is_dir()):
        sample = "X" + sample_dir.name
        cols = read_features_symbols(glob.glob(str(sample_dir / "features.tsv*"))[0])
        best = max(range(len(cols)), key=lambda k: len(set(cols[k]) & bulk_symbols))
        genes = np.asarray(cols[best]).astype(str)
        matrix = mmread(glob.glob(str(sample_dir / "matrix.mtx*"))[0]).tocsr()
        if matrix.shape[0] != len(genes):
            matrix = matrix.T.tocsr()
        # Apply the same cell QC as the single-cell composition census.
        from sc_project_cordes_native import build_markers
        markers, profile = build_markers(sig, rgenes, set(genes))
        _, qc_idx, _, _, _ = type_cells(matrix, genes, markers, profile)
        totals = np.asarray(matrix[:, qc_idx].sum(axis=1)).ravel()
        sc[sample] = pd.Series(totals, index=genes).groupby(level=0).sum()

    sc = pd.DataFrame(sc).fillna(0.0)
    ids = sorted(set(sc.columns) & set(bulk.columns))
    common = sc.index.intersection(bulk.index)
    sc_log = log_cp10k(sc.loc[common, ids])
    bulk_log = log_cp10k(bulk.loc[common, ids])
    # Remove genes undetected from every profile: zeros otherwise inflate similarity.
    informative = ((sc_log > 0).any(axis=1) & (bulk_log > 0).any(axis=1))
    sc_log, bulk_log = sc_log.loc[informative], bulk_log.loc[informative]

    corr = np.corrcoef(sc_log.to_numpy().T, bulk_log.to_numpy().T)[:len(ids), len(ids):]
    corr_df = pd.DataFrame(corr, index=ids, columns=ids)
    corr_df.to_csv(HERE / "matched_pair_expression_correlation.csv")
    rows = []
    for sample in ids:
        values = corr_df.loc[sample].sort_values(ascending=False)
        rows.append({
            "sample": sample,
            "matched_pearson": corr_df.loc[sample, sample],
            "matched_rank_of_16": int(values.index.get_loc(sample)) + 1,
            "best_bulk": values.index[0],
            "best_pearson": values.iloc[0],
            "median_mismatched_pearson": corr_df.loc[sample].drop(sample).median(),
        })
    pairs = pd.DataFrame(rows).sort_values("matched_rank_of_16")
    pairs.to_csv(HERE / "matched_pair_expression_validation.csv", index=False)
    print(f"samples={len(ids)} common_informative_genes={len(sc_log)}")
    print(pairs.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nmedian matched r=%.3f; median mismatched r=%.3f; matched top-1=%d/%d" % (
        pairs.matched_pearson.median(), pairs.median_mismatched_pearson.median(),
        (pairs.matched_rank_of_16 == 1).sum(), len(pairs)))


if __name__ == "__main__":
    main()
