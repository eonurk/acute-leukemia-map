"""Benchmark Cordes-native NNLS bulk fractions against matched sc projection."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

HERE = Path(__file__).resolve().parent

GROUPS = {
    "primitive": ["HSC", "MPP", "LMPP", "CLP", "CMP", "MKP"],
    "myeloid": ["ClassicalMono", "NonClassicalMono", "cDC", "pDC", "EoBasoMast"],
    "ery/mega": ["Erythroid"],
    "B": ["ProB", "PreB", "ImmatureB", "MatureB", "Plasma"],
    "T/NK": ["BMT", "NK", "CD4", "CD8", "DN1", "DN2", "DN3", "ISP", "DP_CD3min", "DP_CD3plus"],
}
IMPOSSIBLE_AML = ["DN1", "DN2", "DN3", "ISP", "DP_CD3min", "DP_CD3plus"]


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    cov = ((x - x.mean()) * (y - y.mean())).mean()
    den = x.var() + y.var() + (x.mean() - y.mean()) ** 2
    return 2 * cov / den if den > 0 else np.nan


def clr(v, eps=1e-4):
    v = np.asarray(v, float) + eps
    return np.log(v) - np.log(v).mean()


def metrics(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
    return {
        "pearson": r,
        "ccc": ccc(x, y),
        "rmse": float(np.sqrt(((x - y) ** 2).mean())),
        "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)),
        "aitchison": float(np.linalg.norm(clr(x) - clr(y))),
        "jsd": float(jensenshannon(x + 1e-12, y + 1e-12) ** 2),
    }


def coarse(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for group, members in GROUPS.items():
        use = [m for m in members if m in cols]
        out[group] = df[use].sum(1) if use else 0.0
    return out.div(out.sum(1), axis=0).fillna(0.0)


def summarize(truth: pd.DataFrame, pred: pd.DataFrame, cols: list[str], scope: str) -> tuple[pd.DataFrame, pd.Series]:
    rows = []
    T = truth[cols].div(truth[cols].sum(1), axis=0)
    P = pred[cols].div(pred[cols].sum(1), axis=0)
    for sample in truth.index:
        rows.append({"sample": sample, "scope": scope, **metrics(T.loc[sample], P.loc[sample])})
    per = pd.DataFrame(rows)
    return per, per[["pearson", "ccc", "rmse", "cosine", "aitchison", "jsd"]].mean()


def main() -> None:
    truth = pd.read_csv(HERE / "sc_composition_cordes_native.csv", index_col=0)
    pred = pd.read_csv(HERE / "cordes_native_nnls_composition.csv", index_col=0).reindex(truth.index)
    states = list(truth.columns)
    no_thymic = [s for s in states if s not in IMPOSSIBLE_AML]

    all_per, all_sum = summarize(truth, pred, states, "all_cordes_native")
    nt_per, nt_sum = summarize(truth, pred, no_thymic, "no_thymic")
    pd.concat([nt_per, all_per]).to_csv(HERE / "benchmark_cordes_native_nnls_persample.csv", index=False)

    coarse_rows = []
    for scope, cols in [("no_thymic", no_thymic), ("all_cordes_native", states)]:
        T = coarse(truth[cols], cols)
        P = coarse(pred[cols], cols)
        for sample in truth.index:
            coarse_rows.append({"sample": sample, "scope": scope, **metrics(T.loc[sample], P.loc[sample])})
    coarse_per = pd.DataFrame(coarse_rows)
    coarse_per.to_csv(HERE / "benchmark_cordes_native_nnls_coarse_persample.csv", index=False)

    summary = pd.DataFrame({
        "fine_no_thymic": nt_sum,
        "fine_all": all_sum,
        "coarse_no_thymic": coarse_per[coarse_per.scope == "no_thymic"][["pearson", "ccc", "rmse", "cosine", "aitchison", "jsd"]].mean(),
        "coarse_all": coarse_per[coarse_per.scope == "all_cordes_native"][["pearson", "ccc", "rmse", "cosine", "aitchison", "jsd"]].mean(),
    }).T
    summary.index.name = "scope"
    summary.to_csv(HERE / "benchmark_cordes_native_nnls_summary.csv")
    print(summary.round(3).to_string())
    make_figure(truth, pred, no_thymic, states)


def make_figure(truth: pd.DataFrame, pred: pd.DataFrame, no_thymic: list[str], states: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "primitive": "#3b6fb0",
        "myeloid": "#e0872a",
        "ery/mega": "#c0504d",
        "B": "#6aa84f",
        "T/NK": "#8e7cc3",
    }
    state_group = {s: g for g, members in GROUPS.items() for s in members}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))

    T = truth[no_thymic].div(truth[no_thymic].sum(1), axis=0)
    P = pred[no_thymic].div(pred[no_thymic].sum(1), axis=0)
    for state in no_thymic:
        axes[0].scatter(T[state], P[state], s=25, alpha=.72,
                        color=colors.get(state_group.get(state, "myeloid"), "#777"),
                        edgecolors="none")
    lim = max(float(T.max().max()), float(P.max().max())) * 1.05
    axes[0].plot([0, lim], [0, lim], "k--", lw=.8, alpha=.5)
    axes[0].set_title("Cordes-native fine states\nno thymic AML states")
    axes[0].set_xlabel("single-cell projected fraction")
    axes[0].set_ylabel("bulk NNLS fraction")
    axes[0].set_xlim(0, lim)
    axes[0].set_ylim(0, lim)

    Tc = coarse(truth[no_thymic], no_thymic)
    Pc = coarse(pred[no_thymic], no_thymic)
    for group in GROUPS:
        axes[1].scatter(Tc[group], Pc[group], s=42, alpha=.78,
                        color=colors[group], edgecolors="none", label=group)
    lim = max(float(Tc.max().max()), float(Pc.max().max())) * 1.05
    axes[1].plot([0, lim], [0, lim], "k--", lw=.8, alpha=.5)
    axes[1].set_title("Cordes-native coarse lineages\nno thymic AML states")
    axes[1].set_xlabel("single-cell projected fraction")
    axes[1].set_xlim(0, lim)
    axes[1].set_ylim(0, lim)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle("Cordes-native matched Leucegene benchmark: NNLS bulk vs projected scRNA",
                 fontsize=13, y=1.04)
    fig.tight_layout()
    fig.savefig(HERE / "benchmark_cordes_native_nnls.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
