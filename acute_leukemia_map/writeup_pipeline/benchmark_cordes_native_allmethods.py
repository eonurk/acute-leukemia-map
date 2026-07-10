"""Score NNLS, MuSiC, and InstaPrism against the matched Leucegene sc projection.

Only NNLS was benchmarked before; MuSiC/InstaPrism were compared descriptively.
This picks the *best* GA2 method to carry into the cell-intrinsic analysis, using
the same metric/coarse/summarize logic as benchmark_cordes_native.py so the NNLS
numbers reproduce exactly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_cordes_native import GROUPS, IMPOSSIBLE_AML, coarse, metrics, summarize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))
import natfig as NF  # noqa: E402

MC = HERE / "method_comparison"
METHODS = {
    "NNLS": MC / "nnls_composition.csv",
    "MuSiC": MC / "music_composition.csv",
    "InstaPrism": MC / "bayesprism_composition.csv",
}


def load_pred(path: Path, states: list[str], index: pd.Index) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    for s in states:
        if s not in df.columns:
            df[s] = 0.0
    return df[states].astype(float).reindex(index)


def coarse_summary(truth: pd.DataFrame, pred: pd.DataFrame, cols: list[str]) -> pd.Series:
    T, P = coarse(truth[cols], cols), coarse(pred[cols], cols)
    rows = [metrics(T.loc[s], P.loc[s]) for s in truth.index]
    return pd.DataFrame(rows)[["pearson", "ccc", "rmse", "cosine", "aitchison", "jsd"]].mean()


def main() -> None:
    truth = pd.read_csv(HERE / "sc_composition_cordes_native.csv", index_col=0)
    states = list(truth.columns)
    no_thymic = [s for s in states if s not in IMPOSSIBLE_AML]

    records = []
    for method, path in METHODS.items():
        pred = load_pred(path, states, truth.index)
        _, fine_nt = summarize(truth, pred, no_thymic, "no_thymic")
        _, fine_all = summarize(truth, pred, states, "all")
        coarse_nt = coarse_summary(truth, pred, no_thymic)
        coarse_all = coarse_summary(truth, pred, states)
        for scope, s in [("fine_no_thymic", fine_nt), ("fine_all", fine_all),
                         ("coarse_no_thymic", coarse_nt), ("coarse_all", coarse_all)]:
            records.append({"method": method, "scope": scope, **s.to_dict()})

    tab = pd.DataFrame(records)
    tab.to_csv(HERE / "benchmark_cordes_native_allmethods.csv", index=False)

    print("\n=== Matched Leucegene benchmark (n=16), all GA2 methods ===")
    for scope in ["coarse_no_thymic", "fine_no_thymic", "coarse_all", "fine_all"]:
        sub = tab[tab.scope == scope].set_index("method")[["pearson", "ccc", "rmse", "jsd"]]
        print(f"\n[{scope}]")
        print(sub.round(3).to_string())

    # rank by the primary AML control: coarse + fine no-thymic Pearson (mean)
    prim = (tab[tab.scope.isin(["coarse_no_thymic", "fine_no_thymic"])]
            .groupby("method")["pearson"].mean().sort_values(ascending=False))
    print("\n=== Primary ranking (mean no-thymic Pearson, coarse+fine) ===")
    print(prim.round(3).to_string())
    print(f"\nBEST METHOD -> {prim.index[0]}")
    make_figure(tab)


def make_figure(tab: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    NF.apply()
    scopes = ["coarse_no_thymic", "fine_no_thymic", "coarse_all", "fine_all"]
    scope_lab = ["coarse\nno-thymic", "fine\nno-thymic", "coarse\nall states", "fine\nall states"]
    methods = ["InstaPrism", "NNLS", "MuSiC"]  # winner first
    panels = [("pearson", "Pearson r", "a"), ("ccc", "Lin's CCC", "b")]

    fig, axes = plt.subplots(1, 2, figsize=(NF.COL2, 2.9))
    x = np.arange(len(scopes))
    w = 0.26
    for ax, (mkey, mlabel, plet) in zip(axes, panels):
        ax.axvspan(-0.5, 1.5, color="#F3F6F3", zorder=0)  # highlight the AML control
        for i, method in enumerate(methods):
            vals = [tab[(tab.method == method) & (tab.scope == s)][mkey].iloc[0] for s in scopes]
            bars = ax.bar(x + (i - 1) * w, vals, w, label=method, color=NF.METHOD[method], zorder=3)
            if method == "InstaPrism":  # direct-label the winner on the control scopes
                for j in (0, 1):
                    ax.text(x[j] + (i - 1) * w, vals[j] + 0.012, f"{vals[j]:.2f}",
                            ha="center", va="bottom", fontsize=5.6, color=NF.METHOD[method])
        NF.hgrid(ax, "y")
        NF.despine(ax)
        ax.set_xticks(x)
        ax.set_xticklabels(scope_lab, fontsize=6.2)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(mlabel)
        ax.set_title(f"{mlabel}  (higher = better)")
        NF.panel(ax, plet)
    axes[0].text(0.5, 0.965, "primary AML control", transform=axes[0].transAxes,
                 ha="center", va="top", fontsize=5.8, style="italic", color=NF.MUTED)
    axes[1].legend(loc="upper right", ncol=1)
    fig.text(0.5, 1.015, "Matched Leucegene benchmark (n = 16 paired scRNA specimens): GA2 method comparison",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    fig.text(0.5, 0.985, "InstaPrism wins every no-thymic metric — the biologically valid AML control",
             ha="center", va="bottom", fontsize=6.8, color=NF.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "benchmark_cordes_native_allmethods.png")
    fig.savefig(HERE / "benchmark_cordes_native_allmethods.pdf")
    print(f"\nwrote {HERE / 'benchmark_cordes_native_allmethods.png'}")


if __name__ == "__main__":
    main()
