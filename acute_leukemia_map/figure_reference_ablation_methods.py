"""Render isolated NNLS/InstaPrism reference-ablation figures.

No production figure or theta table is overwritten.  The two panels show (1)
matched single-cell validation and (2) lesion-level seven-family fingerprints.
"""
from __future__ import annotations

from pathlib import Path
import sys
import json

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


def _coarse(d: pd.DataFrame) -> pd.DataFrame:
    groups = {g: [s for s, lin in MG.STATE_ORDER if lin == g] for g in ["primitive", "myeloid", "ery/mega", "B", "T/NK"]}
    out = pd.DataFrame({g: d[v].sum(axis=1) for g, v in groups.items()})
    return out.div(out.sum(axis=1), axis=0).fillna(0)


def distill_matched_figures(tables: dict[str, dict[str, pd.DataFrame]]) -> None:
    truth_f = pd.read_csv(HERE / "matched_sc_benchmark" / "sc_composition.csv", index_col=0)[NO_THYMIC]
    truth_f = truth_f.div(truth_f.sum(axis=1), axis=0)
    truth_c = _coarse(truth_f)
    records = []
    for method in ("NNLS", "InstaPrism"):
        for ref in ("production", "integrated"):
            p = tables[method][ref].reindex(truth_f.index)
            for label, truth, pred in (("Five broad lineages", truth_c, _coarse(p)),
                                       ("32 non-thymic states", truth_f, p[NO_THYMIC].div(p[NO_THYMIC].sum(axis=1), axis=0))):
                rs = [np.corrcoef(truth.loc[s], pred.loc[s])[0, 1] for s in truth.index]
                records.append((method, ref, label, float(np.nanmean(rs)), rs))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=True)
    for ax, resolution in zip(axes, ("Five broad lineages", "32 non-thymic states")):
        part = [r for r in records if r[2] == resolution]
        for i, (method, ref, _, mean, vals) in enumerate(part):
            x = i // 2 + (-.16 if ref == "production" else .16)
            ax.scatter(np.repeat(x, len(vals)) + np.linspace(-.055, .055, len(vals)), vals, s=9,
                       color=NF.MUTED if ref == "production" else (NF.ORANGE if method == "NNLS" else NF.BLUE), alpha=.45)
            ax.scatter([x], [mean], s=36, marker="D" if ref == "integrated" else "o",
                       color=NF.ORANGE if method == "NNLS" else NF.BLUE, zorder=3)
            ax.text(x, mean + .035, f"{mean:.2f}", ha="center", fontsize=7)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["NNLS", "InstaPrism"]); ax.set_title(resolution, fontsize=9, fontweight="bold")
        ax.set_ylim(-.05, 1.05); ax.grid(axis="y", color=NF.GRID, lw=.5); NF.despine(ax)
    axes[0].set_ylabel("per-specimen Pearson r")
    handles = [plt.Line2D([], [], marker="o", ls="", color=NF.MUTED, label="production"),
               plt.Line2D([], [], marker="D", ls="", color=NF.INK, label="donor-integrated")]
    fig.legend(handles=handles, ncol=2, loc="upper center", frameon=False, fontsize=7)
    fig.suptitle("Matched-sample benchmark: production versus donor-integrated reference", fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "figure_distill_matched_benchmark_reference_ablation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(4, 4, figsize=(8.4, 8.6), sharex=True, sharey=True)
    series = [("NNLS", "production", NF.MUTED, "o"), ("NNLS", "integrated", NF.ORANGE, "o"),
              ("InstaPrism", "production", NF.MUTED, "s"), ("InstaPrism", "integrated", NF.BLUE, "s")]
    for ax, sample in zip(axes.ravel(), truth_f.index):
        ax.plot([0, .6], [0, .6], color=NF.MUTED, lw=.5, ls=(0, (3, 3)))
        for method, ref, color, marker in series:
            p = tables[method][ref].loc[sample, NO_THYMIC].astype(float); p /= p.sum()
            r = np.corrcoef(truth_f.loc[sample], p)[0, 1]
            ax.scatter(truth_f.loc[sample], p, s=7, color=color, marker=marker, alpha=.55, edgecolors="none")
        ax.set_title(sample, fontsize=6); ax.set_xlim(-.02,.62); ax.set_ylim(-.02,.62); ax.tick_params(labelsize=5)
        NF.despine(ax)
    fig.supxlabel("single-cell projected fraction", fontsize=8); fig.supylabel("bulk deconvolved fraction", fontsize=8)
    fig.suptitle("Per-specimen matched validation — NNLS and InstaPrism reference ablation", fontsize=10.5, fontweight="bold", y=.995)
    fig.tight_layout(rect=(.03,.03,1,.965))
    fig.savefig(OUT / "figure_distill_matched_specimens_reference_ablation.png", dpi=220)
    plt.close(fig)


def distill_state_map(tables: dict[str, dict[str, pd.DataFrame]]) -> None:
    rows = MG.rows()
    common_samples = set(tables["InstaPrism"]["production"].index) & set(tables["InstaPrism"]["integrated"].index)
    rows = rows[rows["samples"].apply(lambda ss: any(s in common_samples for s in ss))].reset_index(drop=True)
    samples = [[s for s in r.samples if s in common_samples] for r in rows.itertuples()]
    mats = []
    for ref in ("production", "integrated"):
        t = tables["InstaPrism"][ref][A.CELL_STATE_ORDER]
        m = np.vstack([t.loc[[s for s in ss if s in t.index]].mean().to_numpy() for ss in samples])
        mats.append(m / m.sum(axis=1, keepdims=True))
    z = [(m - m.mean(0)) / np.maximum(m.std(0), 1e-8) for m in mats]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    labels = [f"{r.name} (n={r.n})" for r in rows.itertuples()]
    for ax, mat, title, cmap in zip(axes.ravel(), [mats[0], mats[1], z[0], z[1]],
                                    ["Production · absolute", "Integrated · absolute", "Production · state z-score", "Integrated · state z-score"],
                                    [NF.SEQ, NF.SEQ, NF.DIVERGING, NF.DIVERGING]):
        vmax = np.percentile(mat, 99) if "absolute" in title else np.percentile(np.abs(mat), 99)
        ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0 if "absolute" in title else -vmax, vmax=vmax)
        ax.set_title(title, fontsize=9, fontweight="bold"); ax.set_xticks(range(35)); ax.set_xticklabels(A.CELL_STATE_ORDER, rotation=60, ha="right", fontsize=4.7)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=5.4); ax.tick_params(length=0)
    fig.suptitle("Differentiation-state map — InstaPrism reference ablation", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(.13, .02, 1, .96))
    fig.savefig(OUT / "figure_distill_state_map_reference_ablation.png", dpi=220)
    plt.close(fig)


def distill_intrinsic_figure() -> None:
    with open(OUT / "instaprism_production_comp_vs_intrinsic.json") as f: prod = pd.DataFrame.from_dict(json.load(f), orient="index")
    with open(OUT / "instaprism_donor_integrated_comp_vs_intrinsic.json") as f: integ = pd.DataFrame.from_dict(json.load(f), orient="index")
    common = prod.index.intersection(integ.index)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7))
    for ax, col, title in zip(axes, ["auc_comp", "cell_intrinsic_frac"], ["Composition-only held-out AUC", "Expression share beyond composition"]):
        x, y = prod.loc[common, col], integ.loc[common, col]
        ax.scatter(x, y, s=np.sqrt(prod.loc[common, "n_pos"]) * 5, color=NF.BLUE, alpha=.72, edgecolors="white", lw=.35)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max()); pad=(hi-lo)*.08
        ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], color=NF.MUTED, lw=.7, ls=(0,(3,3)))
        ax.set(xlim=(lo-pad,hi+pad), ylim=(lo-pad,hi+pad), xlabel="production", ylabel="donor-integrated", title=title)
        ax.tick_params(labelsize=7); ax.title.set_fontsize(8.5); NF.despine(ax)
    fig.suptitle("Composition versus intrinsic signal — InstaPrism reference ablation", fontsize=10.5, fontweight="bold")
    fig.text(.5,.01,"Each point is a lesion; point area is carrier count. Diagonal = unchanged conclusion.", ha="center", fontsize=7, color=NF.MUTED)
    fig.tight_layout(rect=(0,.06,1,.93))
    fig.savefig(OUT / "figure_distill_comp_vs_intrinsic_reference_ablation.png", dpi=220)
    plt.close(fig)


def main() -> None:
    tables = {method: {ref: composition(path) for ref, path in paths.items()} for method, paths in SOURCES.items()}
    matched_scatter(tables)
    fingerprints(tables)
    distill_matched_figures(tables)
    distill_state_map(tables)
    distill_intrinsic_figure()
    print(f"wrote {OUT / 'figure_matched_reference_ablation.png'}")
    print(f"wrote {OUT / 'figure_fingerprint_reference_ablation.png'}")


if __name__ == "__main__":
    main()
