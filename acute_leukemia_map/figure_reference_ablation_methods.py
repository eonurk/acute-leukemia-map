"""Render isolated NNLS/InstaPrism reference-ablation figures.

No production figure or theta table is overwritten.  The two panels show (1)
matched single-cell validation and (2) lesion-level seven-family fingerprints.
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "reference_ablation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE / "writeup_pipeline"))
import annotations as A  # noqa: E402
import natfig as NF  # noqa: E402
import merged35 as MG  # noqa: E402

NF.apply()
THYMIC = ["ETP-T", "DN-T", "DP-T"]
NO_THYMIC = [x for x in A.CELL_STATE_ORDER if x not in THYMIC]
FAMILIES = list(A.CELL_STATE_GROUPS)

SOURCES = {
    "NNLS": {
        "production": OUT / "production_nnls.csv",
        "integrated": OUT / "donor_integrated_nnls.csv",
    },
    "InstaPrism": {
        "production": HERE / "writeup_pipeline" / "theta_merged" / "instaprism_theta_merged.csv",
        "integrated": OUT / "donor_integrated_native" / "instaprism" / "instaprism_theta_donor_integrated.csv",
    },
}


def composition(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, index_col=0).reindex(columns=A.CELL_STATE_ORDER, fill_value=0.0)
    meta = pd.read_csv(HERE / "composition.csv", index_col=0)[["lineage", "aberration"]]
    return meta.join(d, how="inner")


def family(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    for name, states in A.CELL_STATE_GROUPS.items():
        out[name] = d[states].sum(axis=1)
    return out.div(out.sum(axis=1), axis=0).fillna(0)


def matched_scatter(tables: dict[str, dict[str, pd.DataFrame]]) -> None:
    truth = pd.read_csv(HERE / "matched_sc_benchmark" / "sc_composition.csv", index_col=0)[NO_THYMIC]
    truth = truth.div(truth.sum(axis=1), axis=0)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.8), sharex=True, sharey=True)
    for col, method in enumerate(("NNLS", "InstaPrism")):
        for row, ref in enumerate(("production", "integrated")):
            ax = axes[row, col]
            pred = tables[method][ref].reindex(truth.index)[NO_THYMIC]
            pred = pred.div(pred.sum(axis=1), axis=0).fillna(0)
            x, y = truth.to_numpy().ravel(), pred.to_numpy().ravel()
            r = np.corrcoef(x, y)[0, 1]
            ax.scatter(x, y, s=5, alpha=0.45, color=NF.BLUE if method == "InstaPrism" else NF.ORANGE, edgecolors="none")
            ax.plot([0, .65], [0, .65], lw=.7, ls=(0, (3, 3)), color=NF.MUTED)
            ax.text(.04, .94, f"r = {r:.3f}", transform=ax.transAxes, va="top", fontsize=8, fontweight="bold")
            ax.set_xlim(-.01, .65); ax.set_ylim(-.01, .65); ax.set_xticks([0, .2, .4, .6]); ax.set_yticks([0, .2, .4, .6])
            ax.tick_params(labelsize=7); NF.despine(ax)
            if row == 0: ax.set_title(method, fontsize=10, fontweight="bold")
            if col == 0: ax.set_ylabel("Integrated reference" if ref == "integrated" else "Production reference", fontsize=8)
    fig.supxlabel("Single-cell projected fraction", fontsize=9, y=.04)
    fig.supylabel("Bulk deconvolved fraction", fontsize=9, x=.04)
    fig.suptitle("Matched validation: production versus donor-integrated reference", fontsize=11, fontweight="bold", y=.995)
    fig.text(.5, .958, "16 matched specimens · 32 no-thymic states · each point is a specimen × state", ha="center", fontsize=7.5, color=NF.MUTED)
    fig.tight_layout(rect=(.06, .06, 1, .94))
    fig.savefig(OUT / "figure_matched_reference_ablation.png", dpi=220)
    plt.close(fig)


def fingerprints(tables: dict[str, dict[str, pd.DataFrame]]) -> None:
    rows = MG.rows()
    names = list(rows["name"])
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8), sharey=True)
    for i, method in enumerate(("NNLS", "InstaPrism")):
        prod, integ = (family(tables[method][k]) for k in ("production", "integrated"))
        mats = []
        for d in (prod, integ):
            m = d.join(tables[method]["production"][["aberration"]]).groupby("aberration")[FAMILIES].mean()
            mats.append(m.reindex(names).fillna(0))
        delta = mats[1] - mats[0]
        for j, (title, mat) in enumerate((("Production", mats[0]), ("Integrated", mats[1]), ("Δ integrated − production", delta))):
            ax = axes[i, j]
            if j < 2:
                im = ax.imshow(mat, aspect="auto", cmap=NF.SEQ, vmin=0, vmax=.75)
            else:
                im = ax.imshow(mat, aspect="auto", cmap="PuOr", norm=TwoSlopeNorm(vcenter=0, vmin=-.25, vmax=.25))
            ax.set_xticks(range(len(FAMILIES))); ax.set_xticklabels(FAMILIES, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(names))); ax.set_yticklabels(
                [f"{row.name} (n={row.n})" for row in rows.itertuples()], fontsize=6.2
            )
            ax.tick_params(length=0); ax.set_title(title, fontsize=9, fontweight="bold")
            for s in ax.spines.values(): s.set_linewidth(.4)
            if j == 2: fig.colorbar(im, ax=ax, fraction=.04, pad=.02).set_label("fraction change", fontsize=7)
        axes[i, 0].set_ylabel(method, fontsize=10, fontweight="bold")
    fig.suptitle("Leukemia composition fingerprints at seven broad state families", fontsize=12, fontweight="bold", y=.995)
    fig.text(.5, .965, "Rows are lesions; columns are donor-balanced reference ablation outputs. Existing write-up figures remain unchanged.", ha="center", fontsize=7.5, color=NF.MUTED)
    fig.tight_layout(rect=(.20, .02, 1, .94))
    fig.savefig(OUT / "figure_fingerprint_reference_ablation.png", dpi=220)
    plt.close(fig)


def main() -> None:
    tables = {method: {ref: composition(path) for ref, path in paths.items()} for method, paths in SOURCES.items()}
    matched_scatter(tables)
    fingerprints(tables)
    print(f"wrote {OUT / 'figure_matched_reference_ablation.png'}")
    print(f"wrote {OUT / 'figure_fingerprint_reference_ablation.png'}")


if __name__ == "__main__":
    main()
