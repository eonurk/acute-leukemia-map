"""Matched bulk-vs-sc benchmark for the merged 17-state Cordes reference.

Scores all states as returned by each method.  In particular, early/late thymic
mass is retained in the vector rather than removed and reclosed before scoring.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


HERE = Path(__file__).resolve().parent
METHOD_DIR = HERE / "method_comparison_17state"
TRUTH = HERE / "sc_composition_cordes_ga2_17state.csv"
METHODS = {
    "NNLS": METHOD_DIR / "nnls_composition.csv",
    "MuSiC": METHOD_DIR / "music_composition.csv",
    "InstaPrism": METHOD_DIR / "instaprism_composition.csv",
}
THYMIC = ["EarlyThymic", "LateThymic"]


def ccc(x: np.ndarray, y: np.ndarray) -> float:
    den = x.var() + y.var() + (x.mean() - y.mean()) ** 2
    return float(2 * np.mean((x - x.mean()) * (y - y.mean())) / den) if den else np.nan


def metrics(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pearson = np.corrcoef(x, y)[0, 1] if x.std() and y.std() else np.nan
    return {
        "pearson": float(pearson),
        "ccc": ccc(x, y),
        "rmse": float(np.sqrt(np.mean((x - y) ** 2))),
        "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)),
        "jsd": float(jensenshannon(x + 1e-12, y + 1e-12) ** 2),
    }


def main() -> None:
    truth = pd.read_csv(TRUTH, index_col=0)
    states = list(truth.columns)
    if not set(THYMIC).issubset(states):
        raise ValueError(f"expected merged thymic states in {TRUTH}")

    rows = []
    for method, path in METHODS.items():
        pred = pd.read_csv(path, index_col=0).reindex(truth.index)
        if list(pred.columns) != states:
            pred = pred.reindex(columns=states)
        if pred.isna().any().any():
            raise ValueError(f"{method} is missing matched samples or states")
        for sample in truth.index:
            t, p = truth.loc[sample].to_numpy(float), pred.loc[sample].to_numpy(float)
            rows.append({
                "sample": sample,
                "method": method,
                **metrics(t, p),
                "truth_thymic_mass": float(truth.loc[sample, THYMIC].sum()),
                "pred_thymic_mass": float(pred.loc[sample, THYMIC].sum()),
            })

    per_sample = pd.DataFrame(rows)
    summary = per_sample.groupby("method")[
        ["pearson", "ccc", "rmse", "cosine", "jsd", "truth_thymic_mass", "pred_thymic_mass"]
    ].mean().reindex(METHODS)
    per_sample.to_csv(HERE / "benchmark_17state_methods_persample.csv", index=False)
    summary.to_csv(HERE / "benchmark_17state_methods_summary.csv")
    print("\n=== 17-state matched benchmark: full vectors, no reclosure (n=%d) ===" % len(truth))
    print(summary.round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    axes[0].bar(summary.index, summary["ccc"], color=["#E69F00", "#009E73", "#0072B2"])
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("mean per-sample Lin's CCC")
    axes[0].set_title("Full 17-state agreement")
    axes[1].bar(summary.index, summary["pred_thymic_mass"], color=["#E69F00", "#009E73", "#0072B2"])
    axes[1].axhline(summary["truth_thymic_mass"].iloc[0], color="#222", lw=1, ls="--", label="sc projected census")
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("mean Early + LateThymic mass")
    axes[1].set_title("Thymic mass retained as error")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "benchmark_17state_methods.png", dpi=180)


if __name__ == "__main__":
    main()
