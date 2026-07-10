"""Story-completion analyses for the Distill write-up.

This module adds the statistical pieces that were missing from the narrative:

1. paired-bootstrap uncertainty for the 16 matched bulk/single-cell benchmark;
2. reference sensitivity of the lesion-level cell-intrinsic ranking; and
3. a pan-lineage stress test showing that thymic assignment replicates in two
   independent T-ALL cohorts despite a measurable non-T-ALL reference baseline.

All outputs are written next to this script and are consumed by
``distill_writeup/index.html``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import merged35 as MG  # noqa: E402
import natfig as NF  # noqa: E402

NF.apply()
RNG = np.random.default_rng(20260710)
METHODS = ["InstaPrism", "MuSiC", "NNLS"]
MCOL = NF.METHOD
LIN5 = ["primitive", "myeloid", "ery/mega", "B", "T/NK"]
COARSE = {g: [s for s, l in MG.STATE_ORDER if l == g] for g in LIN5}


def bootstrap_mean(values: np.ndarray, n_boot: int = 20_000) -> tuple[float, float, float]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan
    take = RNG.integers(0, len(values), size=(n_boot, len(values)))
    means = values[take].mean(axis=1)
    return float(values.mean()), *np.quantile(means, [0.025, 0.975]).astype(float)


def bootstrap_auc(y: np.ndarray, score: np.ndarray, n_boot: int = 10_000) -> tuple[float, float, float]:
    y, score = np.asarray(y, int), np.asarray(score, float)
    obs = float(roc_auc_score(y, score))
    vals = []
    for _ in range(n_boot):
        idx = RNG.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], score[idx]))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return obs, float(lo), float(hi)


def coarse(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({g: df[COARSE[g]].sum(axis=1) for g in LIN5})
    return out.div(out.sum(axis=1), axis=0).fillna(0.0)


def per_sample_r(truth: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    vals = []
    for sample in truth.index:
        x, y = truth.loc[sample].to_numpy(float), pred.loc[sample].to_numpy(float)
        vals.append(np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan)
    return np.asarray(vals)


def method_uncertainty() -> None:
    truth_fine = pd.read_csv(HERE / "sc_composition_merged35.csv", index_col=0)[MG.STATES]
    truth_fine = truth_fine.div(truth_fine.sum(axis=1), axis=0).fillna(0.0)
    no_thymic = [s for s in MG.STATES if s not in MG.THYMIC]
    truth_no_t = truth_fine[no_thymic]
    truth_no_t = truth_no_t.div(truth_no_t.sum(axis=1), axis=0).fillna(0.0)
    truth_coarse = coarse(truth_fine)

    raw: dict[tuple[str, str], np.ndarray] = {}
    rows = []
    for method in METHODS:
        pred = MG.theta(method).reindex(truth_fine.index)
        pred_no_t = pred[no_thymic].div(pred[no_thymic].sum(axis=1), axis=0).fillna(0.0)
        pred_coarse = coarse(pred)
        raw[(method, "coarse")] = per_sample_r(truth_coarse, pred_coarse)
        raw[(method, "fine")] = per_sample_r(truth_no_t, pred_no_t)
        for scope in ["coarse", "fine"]:
            mean, lo, hi = bootstrap_mean(raw[(method, scope)])
            rows.append(dict(method=method, scope=scope, mean_r=mean, ci_low=lo, ci_high=hi,
                             n_samples=int(np.isfinite(raw[(method, scope)]).sum())))
    summary = pd.DataFrame(rows)
    summary.to_csv(HERE / "story_method_uncertainty.csv", index=False)

    diffs = []
    for scope in ["coarse", "fine"]:
        base = raw[("InstaPrism", scope)]
        for other in ["MuSiC", "NNLS"]:
            d = base - raw[(other, scope)]
            mean, lo, hi = bootstrap_mean(d)
            diffs.append(dict(scope=scope, contrast=f"InstaPrism - {other}", mean_delta=mean,
                              ci_low=lo, ci_high=hi, wins=int(np.sum(d > 0)), n=len(d)))
    pd.DataFrame(diffs).to_csv(HERE / "story_method_paired_differences.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(NF.COL2, 2.65), sharey=True)
    for ax, scope in zip(axes, ["coarse", "fine"]):
        d = summary[summary.scope == scope].set_index("method").loc[METHODS]
        y = np.arange(len(METHODS))[::-1]
        for yi, method in zip(y, METHODS):
            r = d.loc[method]
            ax.errorbar(r.mean_r, yi, xerr=[[r.mean_r - r.ci_low], [r.ci_high - r.mean_r]],
                        fmt="o", ms=5.5, color=MCOL[method], capsize=2.5, lw=1.1,
                        markeredgecolor="white", markeredgewidth=0.45, zorder=3)
            ax.text(r.ci_high + 0.025, yi, f"{r.mean_r:.2f}", va="center", fontsize=7,
                    color=MCOL[method], fontweight="bold")
        ax.axvline(0, color=NF.MUTED, lw=0.6)
        ax.set_xlim(-0.05, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("mean per-specimen Pearson r\n(95% bootstrap interval)")
        ax.set_title("Five broad lineages" if scope == "coarse" else "32 non-thymic states")
        NF.hgrid(ax)
        NF.despine(ax)
    axes[0].set_yticks(np.arange(len(METHODS))[::-1], METHODS)
    NF.panel(axes[0], "a", dx=-0.22, dy=1.10)
    NF.panel(axes[1], "b", dx=-0.10, dy=1.10)
    fig.suptitle("Matched bulk–single-cell benchmark", fontsize=9, fontweight="bold", y=0.99)
    fig.text(0.5, 0.915, "16 matched AML specimens · points show means; bars show 95% bootstrap intervals",
             ha="center", va="top", fontsize=6.5, color=NF.MUTED)
    fig.tight_layout(rect=(0.02, 0.0, 1, 0.88), w_pad=2.2)
    fig.savefig(HERE / "figure_method_uncertainty.png")
    fig.savefig(HERE / "figure_method_uncertainty.pdf")
    plt.close(fig)


def intrinsic_stability() -> None:
    merged = json.load(open(HERE / "comp_vs_intrinsic_merged.json"))
    ga2 = json.load(open(HERE / "comp_vs_intrinsic_ga2.json"))
    common = sorted(set(merged) & set(ga2))
    rows = []
    for lesion in common:
        a = float(merged[lesion]["cell_intrinsic_frac"])
        b = float(ga2[lesion]["cell_intrinsic_frac"])
        delta = b - a
        if a <= 0.33 and b <= 0.33:
            verdict = "stable compositional"
        elif a >= 0.50 and b >= 0.50:
            verdict = "stable intrinsic"
        elif abs(delta) >= 0.25 or (a < 0.33 < b) or (b < 0.33 < a):
            verdict = "reference-sensitive"
        else:
            verdict = "intermediate"
        rows.append(dict(lesion=lesion, tier=merged[lesion]["tier"], n=merged[lesion]["n"],
                         merged35=a, ga2=b, delta=delta, abs_delta=abs(delta), verdict=verdict))
    df = pd.DataFrame(rows).sort_values(["verdict", "merged35"])
    rho, p = spearmanr(df.merged35, df.ga2)
    df["spearman_all"] = rho
    df["spearman_p"] = p
    df.to_csv(HERE / "story_intrinsic_stability.csv", index=False)

    colors = {"stable compositional": NF.BLUE, "stable intrinsic": NF.VERM,
              "reference-sensitive": NF.ORANGE, "intermediate": NF.MUTED}
    fig, ax = plt.subplots(figsize=(6.3, 5.5))
    for verdict, part in df.groupby("verdict"):
        ax.scatter(part.merged35, part.ga2, s=18 + 1.2 * np.sqrt(part.n), c=colors[verdict],
                   label=f"{verdict} (n={len(part)})", alpha=0.85, edgecolors="white", linewidths=0.5)
    ax.plot([0, 1], [0, 1], color=NF.MUTED, ls=(0, (3, 3)), lw=0.9)
    ax.axvline(0.33, color=NF.MUTED, lw=0.6, alpha=0.6)
    ax.axhline(0.33, color=NF.MUTED, lw=0.6, alpha=0.6)
    ax.axvline(0.50, color=NF.MUTED, lw=0.6, alpha=0.6)
    ax.axhline(0.50, color=NF.MUTED, lw=0.6, alpha=0.6)
    for row in df.nlargest(9, "abs_delta").itertuples():
        ax.annotate(row.lesion, (row.merged35, row.ga2), xytext=(4, 3), textcoords="offset points",
                    fontsize=6.2, color=NF.INK)
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03),
           xlabel="cell-intrinsic fraction · merged 35-state reference",
           ylabel="cell-intrinsic fraction · Cordes GA2 reference")
    ax.set_title(f"Which lesion conclusions survive a reference change?\nSpearman ρ={rho:.2f} across {len(df)} lesions",
                 fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(alpha=0.16)
    NF.despine(ax)
    fig.tight_layout()
    fig.savefig(HERE / "figure_intrinsic_stability.png")
    fig.savefig(HERE / "figure_intrinsic_stability.pdf")
    plt.close(fig)


def panlineage_validation() -> None:
    meta = MG.meta()
    subgroup = MG.sublineage(meta)
    records = []
    auc_rows = []
    for method in METHODS:
        theta = MG.theta(method)
        m = meta.reindex(theta.index)
        g = subgroup.reindex(theta.index)
        thymic = theta[MG.THYMIC].sum(axis=1)
        source = np.where(g == "TALL", np.where(m["source"].astype(str) == "StJude", "T-ALL · St Jude",
                                                "T-ALL · GSE227832"), g)
        for sample, value, group, src in zip(theta.index, thymic, g, source):
            records.append(dict(sample=sample, method=method, group=group, display_group=src,
                                thymic_mass=float(value)))
        for comparison, neg in [("T-ALL vs AML", "AML"), ("T-ALL vs B-ALL", "BALL")]:
            keep = g.isin(["TALL", neg]).to_numpy()
            y = (g.to_numpy()[keep] == "TALL").astype(int)
            obs, lo, hi = bootstrap_auc(y, thymic.to_numpy()[keep])
            auc_rows.append(dict(method=method, comparison=comparison, auc=obs, ci_low=lo, ci_high=hi))
    long = pd.DataFrame(records)
    long.to_csv(HERE / "story_panlineage_thymic_mass.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(HERE / "story_panlineage_auc.csv", index=False)

    order = ["AML", "BALL", "T-ALL · GSE227832", "T-ALL · St Jude"]
    labels = ["AML", "B-ALL", "T-ALL\nGSE227832", "T-ALL\nSt Jude"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1))
    ax = axes[0]
    inst = long[long.method == "InstaPrism"]
    rng = np.random.default_rng(2)
    for i, group in enumerate(order):
        vals = inst.loc[inst.display_group == group, "thymic_mass"].to_numpy()
        q1, med, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
        lo, hi = np.quantile(vals, [0.05, 0.95])
        ax.vlines(i, lo, hi, color=NF.MUTED, lw=1)
        ax.vlines(i, q1, q3, color=NF.BLUE, lw=8, alpha=0.75)
        ax.scatter([i], [med], s=28, c="white", edgecolors=NF.BLUE, zorder=3)
        take = vals if len(vals) <= 80 else rng.choice(vals, 80, replace=False)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(take)), take, s=7, color=NF.BLUE, alpha=0.18)
        ax.text(i, min(1.01, hi + 0.055), f"median {med:.2f}\nn={len(vals)}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(order)), labels)
    ax.set_ylim(-0.02, 1.08)
    ax.set_ylabel("fraction assigned to ETP/DN/DP thymic states")
    ax.set_title("Independent T-ALL cohorts reproduce\nthe thymic-arrest signal", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.18)
    NF.despine(ax)

    auc = pd.DataFrame(auc_rows)
    ax = axes[1]
    comps = ["T-ALL vs AML", "T-ALL vs B-ALL"]
    offs = [-0.22, 0, 0.22]
    for mi, method in enumerate(METHODS):
        d = auc[auc.method == method].set_index("comparison").loc[comps]
        y = np.arange(len(comps))[::-1] + offs[mi]
        ax.errorbar(d.auc, y, xerr=[d.auc - d.ci_low, d.ci_high - d.auc], fmt="o", ms=6,
                    color=MCOL[method], lw=1.2, capsize=2.5, label=method)
    ax.axvline(0.5, color=NF.MUTED, ls=(0, (3, 3)), lw=0.8)
    ax.set_xlim(0.45, 1.02)
    ax.set_yticks(np.arange(len(comps))[::-1], comps)
    ax.set_xlabel("AUC from thymic mass alone (95% bootstrap interval)")
    ax.set_title("Signal exceeds the non-T-ALL\nreference baseline", fontsize=9.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=0.18)
    NF.despine(ax)
    fig.suptitle("Pan-lineage stress test: replicated biology plus an explicit batch baseline",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(HERE / "figure_panlineage_validation.png")
    fig.savefig(HERE / "figure_panlineage_validation.pdf")
    plt.close(fig)


def main() -> None:
    method_uncertainty()
    intrinsic_stability()
    panlineage_validation()
    print("wrote story-completion statistics and figures")


if __name__ == "__main__":
    main()
