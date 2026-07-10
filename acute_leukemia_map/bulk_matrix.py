"""Bulk expression helpers for the acute-leukemia map.

The original combined matrix contains AML plus the GSE227832 ALL RNA-seq subset.
The map now also appends local St. Jude T-ALL featureCounts files.  Deconvolution
exports should use this module so all methods see the same 1,714-sample universe.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from add_stjude_tall import choose_tall_files, read_counts


ROOT = Path(__file__).resolve().parent.parent
SCAT = Path("/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/8dbabb0a-d0da-41f1-bbbf-5123254173f3/scratchpad/scatlas")


def ensembl_to_symbol() -> dict[str, str]:
    import anndata as ad

    ens = np.array([g.split(".")[0] for g in ad.read_h5ad(SCAT / "aml_scatlas.h5ad", backed="r").var_names])
    symb = np.load(SCAT / "pb_symbols.npy", allow_pickle=True).astype(str)
    out = {}
    for e, s in zip(ens, symb):
        if s and s != "nan":
            out.setdefault(e, s)
    return out


def load_combined_symbol_counts() -> pd.DataFrame:
    e2s = ensembl_to_symbol()
    df = pd.read_csv(ROOT / "RNA-seq" / "combined_with_ALL_counts.csv", index_col=0)
    df.index = [str(g).split(".")[0] for g in df.index]
    df = df[df.index.isin(e2s)]
    df.index = [e2s[g] for g in df.index]
    return df[~df.index.duplicated()].astype(float)


def load_stjude_tall_symbol_counts(stjude_dir: Path | None = None) -> pd.DataFrame:
    stjude_dir = stjude_dir or (ROOT / "RNA-seq" / "ALL" / "StJude")
    selected = choose_tall_files(stjude_dir)
    cols = {}
    for r in selected.itertuples():
        cols[str(r.sample_name)] = read_counts(Path(r.path))
    return pd.DataFrame(cols).fillna(0.0)


def load_expanded_symbol_counts() -> pd.DataFrame:
    """Return gene-symbol counts for AML + GSE ALL + St. Jude T-ALL.

    Rows are gene symbols, columns are sample IDs.  Duplicate St. Jude names are
    impossible after one-per-subject selection, but any accidental overlap with
    the original matrix is prefixed.
    """
    base = load_combined_symbol_counts()
    tall = load_stjude_tall_symbol_counts()
    overlap = set(base.columns) & set(tall.columns)
    if overlap:
        tall = tall.rename(columns={c: f"StJude_{c}" for c in overlap})
    genes = base.index.union(tall.index)
    return pd.concat(
        [base.reindex(genes, fill_value=0.0), tall.reindex(genes, fill_value=0.0)],
        axis=1,
    )
