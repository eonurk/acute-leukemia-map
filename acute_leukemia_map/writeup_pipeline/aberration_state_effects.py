"""Within-lineage state associations for the 27 Global Annotations 2 composition.

This intentionally avoids a raw-composition heatmap.  For each aberration, each
state is compared with all non-carriers from the same disease sublineage using a
centred-log-ratio (CLR) composition.  The output is an effect estimate with a
95% confidence interval and BH-adjusted q value, so small, reproducible shifts
remain visible even where a few broad state classes dominate the raw fractions.

These are association estimates.  AML genetic lesions overlap, therefore they
are not a multivariable causal attribution to an individual lesion.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_ind

HERE = Path(__file__).resolve().parent
COMPOSITION = HERE / "method_comparison" / "bayesprism_composition.csv"
ROWS = HERE / "method_comparison" / "aberration_rows.csv"

STATES = ["HSC", "MPP", "LMPP", "CMP", "CLP", "EoBasoMast", "ClassicalMono",
          "NonClassicalMono", "cDC", "pDC", "Erythroid", "MKP", "ProB", "PreB",
          "ImmatureB", "MatureB", "Plasma", "BMT", "NK", "CD4", "CD8", "DN1",
          "DN2", "DN3", "ISP", "DP_CD3min", "DP_CD3plus"]
STATE_GROUP = {
    **{s: "primitive" for s in ["HSC", "MPP", "LMPP", "CMP", "CLP"]},
    **{s: "myeloid" for s in ["EoBasoMast", "ClassicalMono", "NonClassicalMono", "cDC", "pDC"]},
    **{s: "ery/mega" for s in ["Erythroid", "MKP"]},
    **{s: "B" for s in ["ProB", "PreB", "ImmatureB", "MatureB", "Plasma"]},
    **{s: "T/NK" for s in ["BMT", "NK", "CD4", "CD8"]},
    **{s: "thymic" for s in ["DN1", "DN2", "DN3", "ISP", "DP_CD3min", "DP_CD3plus"]},
}
COLORS = {"primitive": "#3B6FB0", "myeloid": "#E0872A", "ery/mega": "#C0504D",
          "B": "#6AA84F", "T/NK": "#8064A2", "thymic": "#4C8C8C"}


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjustment, preserving the input order."""
    p_values = np.asarray(p_values, float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    n = len(ranked)
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def mean_difference_ci(carrier: np.ndarray, control: np.ndarray) -> tuple[float, float, float]:
    """Welch interval for the CLR mean difference, carrier minus control."""
    n1, n0 = len(carrier), len(control)
    mean = float(carrier.mean() - control.mean())
    v1, v0 = carrier.var(ddof=1), control.var(ddof=1)
    se2 = v1 / n1 + v0 / n0
    if not se2:
        return mean, mean, mean
    dof = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v0 / n0) ** 2 / (n0 - 1))
    half = float(t.ppf(0.975, dof) * np.sqrt(se2))
    return mean, mean - half, mean + half


def load() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    comp = pd.read_csv(COMPOSITION, index_col=0)
    rows = pd.read_csv(ROWS)
    # The broad T-ALL row is a useful benchmark control, but duplicates all its finer subtypes.
    rows = rows[rows["name"] != "T-ALL"].copy().reset_index(drop=True)
    rows["samples"] = rows["samples"].apply(ast.literal_eval)
    samples = comp.index.to_numpy()
    by_sample = {sample: i for i, sample in enumerate(samples)}
    group = np.where(comp["lineage"].to_numpy() == "AML", "AML",
                     np.where(comp["aberration"].astype(str).to_numpy() == "T-ALL", "T-ALL", "B-ALL"))
    fractions = comp[STATES].to_numpy(float)
    clr = np.log(fractions + 1e-4)
    clr -= clr.mean(axis=1, keepdims=True)
    return rows, comp, clr, np.array([by_sample[s] for s in samples])


def estimate_effects(rows: pd.DataFrame, comp: pd.DataFrame, clr: np.ndarray) -> pd.DataFrame:
    sample_pos = {sample: i for i, sample in enumerate(comp.index)}
    group = np.where(comp["lineage"].to_numpy() == "AML", "AML",
                     np.where(comp["aberration"].astype(str).to_numpy() == "T-ALL", "T-ALL", "B-ALL"))
    records = []
    for lesion in rows.itertuples(index=False):
        carrier = np.array([sample_pos[s] for s in lesion.samples if s in sample_pos], dtype=int)
        if len(carrier) < 8:
            continue
        sublineage = group[carrier[0]]
        if not np.all(group[carrier] == sublineage):
            raise ValueError(f"{lesion.name}: carrier samples span sublineages")
        is_carrier = np.zeros(len(comp), dtype=bool)
        is_carrier[carrier] = True
        control = np.where((group == sublineage) & ~is_carrier)[0]
        for j, state in enumerate(STATES):
            estimate, low, high = mean_difference_ci(clr[carrier, j], clr[control, j])
            _, p = ttest_ind(clr[carrier, j], clr[control, j], equal_var=False)
            records.append({
                "lineage": sublineage,
                "tier": lesion.tier,
                "aberration": lesion.name,
                "n_carrier": len(carrier),
                "n_control": len(control),
                "state": state,
                "state_group": STATE_GROUP[state],
                "delta_clr": estimate,
                "ci_low": low,
                "ci_high": high,
                "p_value": float(p),
            })
    table = pd.DataFrame(records)
    table["q_value"] = bh_fdr(table["p_value"].to_numpy())
    table["direction"] = np.where(table["delta_clr"] >= 0, "enriched", "depleted")
    table["state_rank_within_aberration"] = table.groupby("aberration")["delta_clr"].rank(
        method="first", ascending=False
    ).astype(int)
    return table


def select_plot_rows(effects: pd.DataFrame) -> pd.DataFrame:
    """Show the strongest evidence, while retaining at least two signals per lesion."""
    selected = []
    for _, frame in effects.groupby("aberration", sort=False):
        enriched = frame.sort_values("delta_clr", ascending=False).head(2)
        depleted = frame.sort_values("delta_clr", ascending=True).head(1)
        significant = frame[frame["q_value"] <= 0.10].sort_values("delta_clr", key=np.abs, ascending=False).head(4)
        selected.append(pd.concat([enriched, depleted, significant]).drop_duplicates("state"))
    out = pd.concat(selected, ignore_index=True)
    return out.sort_values(["lineage", "tier", "aberration", "delta_clr"],
                           ascending=[True, True, True, False]).reset_index(drop=True)


def make_figure(plot_rows: pd.DataFrame) -> None:
    lineage_order = ["AML", "B-ALL", "T-ALL"]
    panels = [plot_rows[plot_rows.lineage == lineage].copy() for lineage in lineage_order]
    heights = [max(2.8, 0.20 * len(panel) + 0.65) for panel in panels]
    fig, axes = plt.subplots(1, 3, figsize=(14.8, max(heights)), sharex=True)
    global_limit = max(0.35, float(np.max(np.abs(plot_rows[["ci_low", "ci_high"]].to_numpy()))) * 1.08)
    for ax, lineage, table in zip(axes, lineage_order, panels):
        table = table.reset_index(drop=True)
        y = np.arange(len(table))
        ax.axvline(0, color="#565656", lw=0.8, zorder=1)
        for i, row in table.iterrows():
            color = COLORS[row.state_group]
            ax.plot([row.ci_low, row.ci_high], [i, i], color=color, lw=1.0, zorder=2)
            ax.scatter(row.delta_clr, i, s=22, color=color if row.q_value <= .10 else "white",
                       edgecolor=color, linewidth=0.9, zorder=3)
        labels = [f"{row.aberration}  ·  {row.state}" for row in table.itertuples()]
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.1)
        ax.set_ylim(len(table) - .5, -.5); ax.set_xlim(-global_limit, global_limit)
        ax.grid(axis="x", color="#dddddd", lw=.55); ax.set_axisbelow(True)
        ax.set_title(f"{lineage}  (within-lineage control)", loc="left", fontsize=9, fontweight="bold")
        ax.set_xlabel("relative state enrichment (CLR difference)", fontsize=7)
        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=6.5)

    legend = [Line2D([0], [0], marker="o", linestyle="", markerfacecolor=COLORS[group],
                     markeredgecolor=COLORS[group], label=group, markersize=5)
              for group in COLORS]
    legend += [Line2D([0], [0], marker="o", linestyle="", markerfacecolor="white",
                      markeredgecolor="#555555", label="q > 0.10", markersize=5),
               Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#555555",
                      markeredgecolor="#555555", label="q ≤ 0.10", markersize=5)]
    fig.legend(handles=legend, loc="upper center", ncol=7, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Aberration-associated differentiation shifts", x=.01, ha="left", y=1.035,
                 fontsize=11, fontweight="bold")
    fig.text(.01, 1.008,
             "Carrier versus all non-carriers within AML, B-ALL, or T-ALL · point = CLR mean difference · line = 95% Welch CI · filled = BH q ≤ 0.10",
             ha="left", va="bottom", fontsize=7.2, color="#4a4a4a")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(HERE / "figure_aberration_state_effects.png", dpi=220, bbox_inches="tight")
    fig.savefig(HERE / "figure_aberration_state_effects.pdf", bbox_inches="tight")


def make_aberration_summary(effects: pd.DataFrame) -> pd.DataFrame:
    """One row per aberration, tying the strongest shifts to held-out AUC results."""
    intrinsic = json.load(open(HERE / "comp_vs_intrinsic_ga2.json"))
    rows = []
    for lesion, frame in effects.groupby("aberration", sort=False):
        top_up = frame.sort_values("delta_clr", ascending=False).iloc[0]
        top_down = frame.sort_values("delta_clr", ascending=True).iloc[0]
        record = {
            "aberration": lesion,
            "lineage": top_up.lineage,
            "tier": top_up.tier,
            "n_carrier": int(top_up.n_carrier),
            "top_enriched_state": top_up.state,
            "top_enriched_delta_clr": top_up.delta_clr,
            "top_enriched_q": top_up.q_value,
            "top_depleted_state": top_down.state,
            "top_depleted_delta_clr": top_down.delta_clr,
            "top_depleted_q": top_down.q_value,
        }
        if lesion in intrinsic:
            record.update({
                "auc_composition": intrinsic[lesion]["auc_comp"],
                "auc_composition_plus_expression": intrinsic[lesion]["auc_both"],
                "cell_intrinsic_fraction": intrinsic[lesion]["cell_intrinsic_frac"],
            })
        rows.append(record)
    return pd.DataFrame(rows)


def main() -> None:
    rows, comp, clr, _ = load()
    effects = estimate_effects(rows, comp, clr)
    selected = select_plot_rows(effects)
    summary = make_aberration_summary(effects)
    effects.to_csv(HERE / "aberration_state_effects_27state.csv", index=False)
    selected.to_csv(HERE / "aberration_state_effects_27state_plotted.csv", index=False)
    summary.to_csv(HERE / "aberration_composition_intrinsic_summary_27state.csv", index=False)
    make_figure(selected)
    print(f"tested {len(effects)} lesion-state associations across {effects.aberration.nunique()} lesions")
    print(f"q<=0.10: {(effects.q_value <= .10).sum()} associations")
    print("largest positive effects:")
    print(effects.sort_values("delta_clr", ascending=False).head(12)[
        ["aberration", "state", "delta_clr", "ci_low", "ci_high", "q_value"]
    ].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
