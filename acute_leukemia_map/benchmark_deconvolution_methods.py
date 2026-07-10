"""Benchmark NNLS, MuSiC, and BayesPrism/InstaPrism deconvolution outputs.

These are objective proxy checks, not ground truth flow/sorting measurements:
  1. reconstruction fit on held-out marker genes against the common reference
  2. expected lineage mass for AML, B-ALL, and T-ALL samples

Outputs are written under acute_leukemia_map/deconv_method_comparison/.
"""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "deconv_method_comparison"
REFERENCE = Path(os.environ.get("REFERENCE_NPZ", HERE / "reference_cordes_fine.npz"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import annotations as A
from bulk_matrix import load_expanded_symbol_counts
from compare_deconvolution_methods import method_tables

PER_STATE_MARKERS = 200


def load_or_build_method_tables() -> dict[str, pd.DataFrame]:
    paths = {
        "NNLS": OUT / "nnls_composition.csv",
        "MuSiC": OUT / "music_composition.csv",
        "BayesPrism": OUT / "bayesprism_composition.csv",
    }
    if all(p.exists() for p in paths.values()):
        return {m: pd.read_csv(p, index_col=0) for m, p in paths.items()}
    OUT.mkdir(exist_ok=True)
    tables = method_tables()
    for method, table in tables.items():
        table.to_csv(OUT / f"{method.lower()}_composition.csv")
    return tables


def state_ordered_reference() -> tuple[np.ndarray, np.ndarray]:
    ref = np.load(REFERENCE, allow_pickle=True)
    genes = np.array([str(g) for g in ref["genes"]])
    states = [str(c) for c in ref["celltypes"]]
    pos = {s: i for i, s in enumerate(states)}
    missing = [s for s in A.CELL_STATE_ORDER if s not in pos]
    if missing:
        raise ValueError(f"reference is missing canonical states: {missing}")
    return ref["sig"][:, [pos[s] for s in A.CELL_STATE_ORDER]].astype(float), genes


def marker_genes(sig: np.ndarray, genes: np.ndarray, count_genes: set[str]) -> list[str]:
    shared = np.array(sorted(set(genes) & count_genes))
    rpos = {g: i for i, g in enumerate(genes)}
    idx = np.array([rpos[g] for g in shared])
    rs = sig[idx]
    logr = np.log1p(rs)
    markers: set[str] = set()
    for j in range(rs.shape[1]):
        spec = logr[:, j] - np.delete(logr, j, axis=1).max(1)
        for k in np.argsort(spec)[::-1][:PER_STATE_MARKERS]:
            markers.add(str(shared[k]))
    return sorted(markers)


def cp10k(counts: pd.DataFrame) -> pd.DataFrame:
    lib = counts.sum(axis=0).replace(0, np.nan)
    return counts.div(lib, axis=1).mul(1e4).fillna(0.0)


def reconstruction_scores(methods: dict[str, pd.DataFrame]) -> pd.DataFrame:
    counts = load_expanded_symbol_counts()
    sig, genes = state_ordered_reference()
    markers = marker_genes(sig, genes, set(counts.index))

    gpos = {g: i for i, g in enumerate(genes)}
    r = sig[[gpos[g] for g in markers], :]
    bulk = cp10k(counts.loc[markers, next(iter(methods.values())).index]).T.to_numpy(float)

    records = []
    for method, table in methods.items():
        f = table[A.CELL_STATE_ORDER].to_numpy(float)
        pred = f @ r.T
        for sample, y, yhat in zip(table.index, bulk, pred):
            yc = y - y.mean()
            pc = yhat - yhat.mean()
            pear = float((yc @ pc) / (np.linalg.norm(yc) * np.linalg.norm(pc) + 1e-12))
            cos = float((y @ yhat) / (np.linalg.norm(y) * np.linalg.norm(yhat) + 1e-12))
            rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
            records.append({
                "sample": sample,
                "method": method,
                "pearson_marker_reconstruction": pear,
                "cosine_marker_reconstruction": cos,
                "rmse_marker_reconstruction": rmse,
                "n_marker_genes": len(markers),
            })
    return pd.DataFrame(records)


def sample_group(row: pd.Series) -> str:
    if row["lineage"] == "AML":
        return "AML"
    if str(row.get("aberration", "")) == "T-ALL":
        return "T-ALL"
    if str(row.get("source", "")) == "StJude" and pd.notna(row.get("stjude_tall_subtype", np.nan)):
        return "T-ALL"
    return "B-ALL"


def lineage_scores(methods: dict[str, pd.DataFrame]) -> pd.DataFrame:
    expected = {
        "AML": (
            A.CELL_STATE_GROUPS["stem/progenitor"]
            + A.CELL_STATE_GROUPS["granulocyte/monocyte"]
            + A.CELL_STATE_GROUPS["dendritic"]
            + A.CELL_STATE_GROUPS["erythroid/megakaryocytic"]
        ),
        "B-ALL": A.CELL_STATE_GROUPS["B-lineage"],
        "T-ALL": A.CELL_STATE_GROUPS["T-lineage"],
    }
    records = []
    for method, table in methods.items():
        groups = table.apply(sample_group, axis=1)
        for sample, grp in groups.items():
            records.append({
                "sample": sample,
                "method": method,
                "sample_group": grp,
                "expected_lineage_mass": float(table.loc[sample, expected[grp]].sum()),
            })
    return pd.DataFrame(records)


def summarize(recon: pd.DataFrame, lineage: pd.DataFrame) -> pd.DataFrame:
    a = recon.groupby("method").agg(
        median_pearson=("pearson_marker_reconstruction", "median"),
        median_cosine=("cosine_marker_reconstruction", "median"),
        median_rmse=("rmse_marker_reconstruction", "median"),
    )
    b = lineage.groupby(["method", "sample_group"])["expected_lineage_mass"].median().unstack()
    return a.join(b).reset_index()


def plot_summary(recon: pd.DataFrame, lineage: pd.DataFrame, path: Path) -> None:
    methods = ["NNLS", "MuSiC", "BayesPrism"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    axes[0].boxplot(
        [recon.loc[recon.method == m, "pearson_marker_reconstruction"] for m in methods],
        tick_labels=methods,
        showfliers=False,
    )
    axes[0].set_title("Marker-gene reconstruction")
    axes[0].set_ylabel("Pearson r")
    axes[0].set_ylim(-0.05, 1.0)

    groups = ["AML", "B-ALL", "T-ALL"]
    width = 0.24
    x = np.arange(len(groups))
    for i, method in enumerate(methods):
        vals = [
            lineage.loc[(lineage.method == method) & (lineage.sample_group == g), "expected_lineage_mass"].median()
            for g in groups
        ]
        axes[1].bar(x + (i - 1) * width, vals, width, label=method)
    axes[1].set_title("Expected lineage mass")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(groups)
    axes[1].set_ylabel("median fraction")
    axes[1].set_ylim(0, 1)
    axes[1].legend(frameon=False)

    fig.suptitle("Deconvolution proxy benchmarks, n=1,714 samples", y=1.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    methods = load_or_build_method_tables()
    for table in methods.values():
        A.validate_composition(table)

    recon = reconstruction_scores(methods)
    lineage = lineage_scores(methods)
    summary = summarize(recon, lineage)

    recon.to_csv(OUT / "benchmark_reconstruction_scores.csv", index=False)
    lineage.to_csv(OUT / "benchmark_lineage_scores.csv", index=False)
    summary.to_csv(OUT / "benchmark_summary.csv", index=False)
    with open(OUT / "benchmark_summary.json", "w") as fh:
        json.dump(summary.to_dict(orient="records"), fh, indent=2)
    plot_summary(recon, lineage, OUT / "benchmark_summary.png")
    print(summary.to_string(index=False))
    print(f"wrote benchmark outputs to {OUT}")


if __name__ == "__main__":
    main()
