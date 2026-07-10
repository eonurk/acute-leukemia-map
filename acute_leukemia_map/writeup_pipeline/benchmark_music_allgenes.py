"""Did running MuSiC on all genes (not the 538-gene panel) fix it?

Re-benchmarks marker-MuSiC vs all-genes-MuSiC against the matched Leucegene sc
projection, alongside NNLS and InstaPrism, on the no-thymic AML control; also
reports thymic leakage and distribution entropy.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_cordes_native import IMPOSSIBLE_AML, coarse, metrics, summarize
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import BMM_WORK  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))
import natfig as NF  # noqa: E402

MC = HERE / "method_comparison"
WD = Path(os.environ.get("CORDES_NATIVE_WD",
    str(BMM_WORK / "cordes_native_ga2")))
MUSIC_ALLGENES = WD / "music" / "music_theta_allgenes.csv"


def load_states():
    ref = np.load(HERE / "reference_cordes_native.npz", allow_pickle=True)
    return [str(s) for s in ref["celltypes"]]


def norm(df, states, index):
    for s in states:
        if s not in df.columns:
            df[s] = 0.0
    x = df[states].astype(float).reindex(index)
    return x.div(x.sum(1).replace(0, np.nan), axis=0).fillna(0.0)


def ent(P):
    P = P.div(P.sum(1), axis=0).values
    P = np.clip(P, 1e-12, 1)
    return float(np.mean(-(P * np.log(P)).sum(1)))


def main():
    states = load_states()
    no_thymic = [s for s in states if s not in IMPOSSIBLE_AML]
    truth = pd.read_csv(HERE / "sc_composition_cordes_native.csv", index_col=0)

    preds = {
        "NNLS": pd.read_csv(MC / "nnls_composition.csv", index_col=0),
        "MuSiC (538 markers)": pd.read_csv(MC / "music_composition.csv", index_col=0),
        "MuSiC (all genes)": pd.read_csv(MUSIC_ALLGENES, index_col=0),
        "InstaPrism": pd.read_csv(MC / "bayesprism_composition.csv", index_col=0),
    }

    print("=== Matched Leucegene benchmark (n=16), no-thymic AML control ===")
    print(f'{"method":22s} {"coarse r":>9} {"coarse CCC":>11} {"fine r":>8} {"fine CCC":>9}')
    rows = []
    for name, mat in preds.items():
        P = norm(mat.copy(), states, truth.index)
        _, fine = summarize(truth, P, no_thymic, "nt")
        Tc, Pc = coarse(truth[no_thymic], no_thymic), coarse(P[no_thymic], no_thymic)
        cm = pd.DataFrame([metrics(Tc.loc[s], Pc.loc[s]) for s in truth.index]).mean()
        rows.append(dict(method=name, coarse_r=cm["pearson"], coarse_ccc=cm["ccc"],
                         fine_r=fine["pearson"], fine_ccc=fine["ccc"]))
        print(f'{name:22s} {cm["pearson"]:9.3f} {cm["ccc"]:11.3f} {fine["pearson"]:8.3f} {fine["ccc"]:9.3f}')

    # leakage + shape on all AML (n=1224): need the full 1714-index tables for music-allgenes
    meta = pd.read_csv(MC / "nnls_composition.csv", index_col=0)[["lineage"]]
    print("\n=== AML thymic leakage & distribution shape (n=1224) ===")
    print(f'{"method":22s} {"thymic":>7} {"entropy(no-thy)":>16} {"top-state":>10}')
    for name, mat in preds.items():
        full = mat.reindex(meta.index)
        aml = full.loc[meta.lineage == "AML"]
        thy = aml[IMPOSSIBLE_AML].sum(1) / aml[states].sum(1)
        nt = aml[no_thymic]
        top = (nt.div(nt.sum(1), axis=0)).max(1).mean()
        print(f'{name:22s} {thy.mean():7.2f} {ent(nt):16.2f} {top:10.2f}')

    pd.DataFrame(rows).to_csv(HERE / "benchmark_music_allgenes.csv", index=False)
    make_fig(rows)


def make_fig(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    NF.apply()
    df = pd.DataFrame(rows)
    order = ["MuSiC (538 markers)", "MuSiC (all genes)", "NNLS", "InstaPrism"]
    df = df.set_index("method").loc[order].reset_index()
    color = {"MuSiC (538 markers)": NF.MUTED, "MuSiC (all genes)": NF.GREEN,
             "NNLS": NF.ORANGE, "InstaPrism": NF.BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(NF.COL2, 3.0))
    for ax, (col, lab, plet) in zip(axes, [("coarse_r", "coarse no-thymic Pearson r", "a"),
                                           ("fine_r", "fine no-thymic Pearson r", "b")]):
        x = np.arange(len(df))
        ax.bar(x, df[col], 0.62, color=[color[m] for m in df.method], zorder=3)
        for xi, v in zip(x, df[col]):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(" (", "\n(") for m in df.method], fontsize=6.0)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(lab)
        ax.set_title(lab)
        NF.hgrid(ax, "y"); NF.despine(ax)
        NF.panel(ax, plet)
    fig.text(0.5, 1.01, "Running MuSiC on all genes vs a 538-gene panel (matched n=16)",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "benchmark_music_allgenes.png")
    print(f"\nwrote {HERE / 'benchmark_music_allgenes.png'}")


if __name__ == "__main__":
    main()
