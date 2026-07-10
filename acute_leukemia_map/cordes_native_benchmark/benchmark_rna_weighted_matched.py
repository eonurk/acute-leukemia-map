"""Benchmark 27-state deconvolution against cell-count and UMI-weighted matched scRNA.

The matched scRNA data are valuable validation samples.  Equal-cell fractions answer
"how many cells of each projected state were captured?"  RNA/UMI-weighted fractions
answer the closer (but still capture-biased) question "how much captured RNA came
from each state?", which is the relevant scale for a bulk RNA deconvolution.
"""
from __future__ import annotations

import gzip
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread

from benchmark_cordes_native import IMPOSSIBLE_AML, coarse, metrics, summarize

HERE = Path(__file__).resolve().parent
SCRNA = HERE.parent / "matched_sc_benchmark" / "scrna"
ASSIGNMENTS = HERE / "sc_cell_assignments_cordes_native.csv.gz"

METHODS = {
    "NNLS-540": HERE / "cordes_native_nnls_m20.csv",
    "MuSiC-540": HERE / "method_comparison_27state_m20" / "music_composition.csv",
    "InstaPrism-all-genes": HERE / "method_comparison" / "bayesprism_composition.csv",
}


def read_lines(path: str | Path) -> list[str]:
    path = str(path)
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return [line.rstrip("\n") for line in fh]


def umi_weighted_composition(states: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sum raw UMI counts of the QC-passing, state-projected cells per specimen."""
    assigned = pd.read_csv(ASSIGNMENTS)
    fractions, diagnostics = {}, []
    for sample_dir in sorted(path for path in SCRNA.iterdir() if path.is_dir()):
        specimen = sample_dir.name
        sample = f"X{specimen}"
        barcodes = read_lines(glob.glob(str(sample_dir / "barcodes.tsv*"))[0])
        matrix = mmread(glob.glob(str(sample_dir / "matrix.mtx*"))[0]).tocsr()
        if matrix.shape[1] != len(barcodes):
            matrix = matrix.T.tocsr()
        cell_umis = np.asarray(matrix.sum(axis=0)).ravel().astype(float)
        lookup = pd.Series(cell_umis, index=barcodes, name="umis")
        cells = assigned.loc[assigned["sample"] == sample].copy()
        cells["umis"] = cells["barcode"].map(lookup)
        if cells["umis"].isna().any():
            missing = int(cells["umis"].isna().sum())
            raise ValueError(f"{sample}: {missing} projected barcodes not found in raw matrix")
        by_state = cells.groupby("cordes_state")["umis"].sum().reindex(states, fill_value=0.0)
        fractions[sample] = by_state / by_state.sum()
        diagnostics.append({
            "sample": sample,
            "n_qc_projected_cells": len(cells),
            "total_qc_projected_umis": cells["umis"].sum(),
            "median_cell_umis": cells["umis"].median(),
            "max_cell_umi_share": cells["umis"].max() / cells["umis"].sum(),
        })
    return pd.DataFrame(fractions).T, pd.DataFrame(diagnostics).set_index("sample")


def load_prediction(path: Path, states: list[str], samples: pd.Index) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0)
    for state in states:
        if state not in frame:
            frame[state] = 0.0
    return frame.loc[:, states].astype(float).reindex(samples)


def summarize_scales(truths: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    records, sample_records = [], []
    for truth_name, truth in truths.items():
        states = list(truth.columns)
        no_thymic = [state for state in states if state not in IMPOSSIBLE_AML]
        for method, path in METHODS.items():
            prediction = load_prediction(path, states, truth.index)
            for scope, cols in (("fine_all", states), ("fine_no_thymic", no_thymic)):
                per, summary = summarize(truth, prediction, cols, scope)
                records.append({"truth": truth_name, "method": method, "scope": scope,
                                **summary.to_dict()})
                sample_records.extend({"truth": truth_name, "method": method, **row}
                                      for row in per.to_dict("records"))
            for scope, cols in (("coarse_all", states), ("coarse_no_thymic", no_thymic)):
                T, P = coarse(truth[cols], cols), coarse(prediction[cols], cols)
                per = pd.DataFrame([{"sample": sample, "scope": scope,
                                     **metrics(T.loc[sample], P.loc[sample])}
                                    for sample in truth.index])
                records.append({"truth": truth_name, "method": method, "scope": scope,
                                **per[["pearson", "ccc", "rmse", "cosine", "aitchison", "jsd"]].mean().to_dict()})
                sample_records.extend({"truth": truth_name, "method": method, **row}
                                      for row in per.to_dict("records"))
    return pd.DataFrame(records), pd.DataFrame(sample_records)


def main() -> None:
    cell_count = pd.read_csv(HERE / "sc_composition_cordes_native.csv", index_col=0)
    umi_weighted, diagnostics = umi_weighted_composition(list(cell_count.columns))
    umi_weighted = umi_weighted.reindex(cell_count.index)
    if umi_weighted.isna().any().any():
        raise ValueError("scRNA specimen names do not agree with the cell-count composition")
    umi_weighted.to_csv(HERE / "sc_composition_cordes_native_umi_weighted.csv")
    diagnostics.to_csv(HERE / "sc_umi_weighting_diagnostics.csv")

    state_shift = pd.DataFrame({
        "cell_count_fraction": cell_count.mean(),
        "UMI_weighted_fraction": umi_weighted.mean(),
    })
    state_shift["UMI_minus_cell_count"] = state_shift["UMI_weighted_fraction"] - state_shift["cell_count_fraction"]
    state_shift.sort_values("UMI_minus_cell_count", key=lambda x: x.abs(), ascending=False).to_csv(
        HERE / "sc_umi_weighting_state_shift.csv")

    summary, per_sample = summarize_scales({"sc_cell_count": cell_count, "sc_UMI_weighted": umi_weighted})
    summary.to_csv(HERE / "benchmark_27state_matched_sc_weighting_summary.csv", index=False)
    per_sample.to_csv(HERE / "benchmark_27state_matched_sc_weighting_persample.csv", index=False)

    leakage_rows = []
    for truth_name, truth in (("sc_cell_count", cell_count), ("sc_UMI_weighted", umi_weighted)):
        sources = {"matched_scRNA_truth": truth, **{
            method: load_prediction(path, list(truth.columns), truth.index)
            for method, path in METHODS.items()
        }}
        for source, fractions in sources.items():
            early_thymic = fractions[IMPOSSIBLE_AML].sum(axis=1)
            leakage_rows.append({
                "truth": truth_name,
                "source": source,
                "mean_early_thymic_mass": early_thymic.mean(),
                "median_early_thymic_mass": early_thymic.median(),
                "n_of_16_at_least_5pct": int((early_thymic >= 0.05).sum()),
            })
    leakage = pd.DataFrame(leakage_rows)
    leakage.to_csv(HERE / "benchmark_27state_matched_sc_early_thymic_leakage.csv", index=False)

    print("\n=== Matched scRNA benchmark: comparison target ===")
    for truth in ("sc_cell_count", "sc_UMI_weighted"):
        print(f"\n[{truth}; mean over 16 matched specimens]")
        subset = summary[(summary.truth == truth) & (summary.scope == "fine_all")]
        print(subset.set_index("method")[["pearson", "ccc", "rmse", "jsd"]].round(3).to_string())
    print("\n=== Largest mean state shifts after UMI weighting ===")
    print(state_shift.sort_values("UMI_minus_cell_count", key=lambda x: x.abs(), ascending=False).head(10).round(3).to_string())
    print("\n=== Early-thymic mass audit (expected near zero in these AML samples) ===")
    print(leakage[leakage.truth == "sc_UMI_weighted"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
