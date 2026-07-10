"""Independent single-cell composition check for RUNX1--RUNX1T1 AML.

The bulk analysis places this fusion at the compositional end of the Distill
axis.  Here we ask the narrower, directly observable question: do independent
single-cell specimens carrying the fusion show the same broad-lineage shifts
as the bulk deconvolution?  Donor, rather than cell, is the replicate and the
single-cell effects are adjusted for source study.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "selected_subtypes"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "acute_leukemia_map" / "cordes_native_benchmark"))

from paths import SCATLAS, require  # noqa: E402
import merged35 as MG  # noqa: E402

FUSION = "RUNX1-RUNX1T1"
LINEAGES = ["primitive", "myeloid", "ery/mega", "B", "T/NK"]
SC_LINEAGE = {
    "hematopoietic stem cell": "primitive",
    "common myeloid progenitor": "primitive",
    "granulocyte monocyte progenitor cell": "myeloid",
    "promonocyte": "myeloid",
    "monocyte": "myeloid",
    "plasmacytoid dendritic cell": "myeloid",
    "conventional dendritic cell": "myeloid",
    "megakaryocyte-erythroid progenitor cell": "ery/mega",
    "erythroid lineage cell": "ery/mega",
    "B cell": "B",
    "pro-B cell": "B",
    "plasma cell": "B",
    "T cell": "T/NK",
    "natural killer cell": "T/NK",
}
COL = {"primitive": "#4477AA", "myeloid": "#CC6677", "ery/mega": "#AA3377",
       "B": "#228833", "T/NK": "#66CCEE"}


def single_cell_effects() -> tuple[pd.DataFrame, pd.DataFrame]:
    obs = pd.read_parquet(require(SCATLAS / "obs.parquet"))
    obs = obs[obs["disease"].astype(str) != "normal"].copy()
    obs["broad"] = obs["cell_type"].astype(str).map(SC_LINEAGE)
    obs = obs[obs["broad"].notna()]
    counts = obs.groupby(["donor_id", "broad"], observed=True).size().unstack(fill_value=0)
    counts = counts.reindex(columns=LINEAGES, fill_value=0)
    totals = counts.sum(axis=1)
    counts = counts.loc[totals >= 100]
    prop = counts.div(counts.sum(axis=1), axis=0)

    donor = obs.drop_duplicates("donor_id").set_index("donor_id").reindex(prop.index)
    donor["carrier"] = donor["Translocations"].astype(str).str.contains(FUSION, regex=False).astype(int)
    table = prop.join(donor[["Study", "carrier"]]).reset_index()

    rows = []
    for lineage in LINEAGES:
        fit = smf.ols(f"Q('{lineage}') ~ carrier + C(Study)", data=table).fit(cov_type="HC3")
        lo, hi = fit.conf_int().loc["carrier"]
        rows.append(dict(lineage=lineage, sc_effect=float(fit.params["carrier"]),
                         ci_low=float(lo), ci_high=float(hi), p_value=float(fit.pvalues["carrier"]),
                         carrier_mean=float(table.loc[table.carrier == 1, lineage].mean()),
                         control_mean=float(table.loc[table.carrier == 0, lineage].mean())))
    result = pd.DataFrame(rows)
    result["q_value"] = multipletests(result.p_value, method="fdr_bh")[1]
    result["n_carriers"] = int(table.carrier.sum())
    result["n_controls"] = int((table.carrier == 0).sum())
    return result, table


def bulk_effects() -> pd.DataFrame:
    theta = MG.theta("InstaPrism")
    meta = MG.meta().reindex(theta.index)
    aml = meta["lineage"].astype(str) == "AML"
    carrier = meta["aberration"].astype(str) == FUSION
    broad = pd.DataFrame({g: theta[[s for s, lin in MG.STATE_ORDER if lin == g]].sum(axis=1)
                          for g in LINEAGES})
    rows = []
    for lineage in LINEAGES:
        a = broad.loc[aml & carrier, lineage]
        b = broad.loc[aml & ~carrier, lineage]
        rows.append(dict(lineage=lineage, bulk_effect=float(a.mean() - b.mean()),
                         bulk_carrier_mean=float(a.mean()), bulk_control_mean=float(b.mean()),
                         bulk_n_carriers=len(a), bulk_n_controls=len(b)))
    return pd.DataFrame(rows)


def make_figure(result: pd.DataFrame) -> None:
    x = np.arange(len(result))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    width = 0.34
    ax.bar(x - width / 2, result.sc_effect, width, color=[COL[g] for g in result.lineage],
           label="observed single-cell composition", alpha=0.95)
    ax.errorbar(x - width / 2, result.sc_effect,
                yerr=[result.sc_effect - result.ci_low, result.ci_high - result.sc_effect],
                fmt="none", ecolor="#222", capsize=2.5, lw=0.8)
    ax.bar(x + width / 2, result.bulk_effect, width, color="white", edgecolor=[COL[g] for g in result.lineage],
           linewidth=1.4, label="bulk deconvolution")
    ax.axhline(0, color="#555", lw=0.7)
    ax.set_xticks(x, result.lineage)
    ax.set_ylabel("carrier minus other-AML lineage fraction")
    ax.set_title("RUNX1–RUNX1T1: independent single-cell composition check", loc="left",
                 fontsize=10, fontweight="bold")
    ax.text(0, 1.01, f"single-cell: {int(result.n_carriers.iloc[0])} carriers, "
            f"{int(result.n_controls.iloc[0])} controls; study-adjusted HC3 intervals",
            transform=ax.transAxes, fontsize=7, color="#666", va="bottom")
    ax.legend(frameon=False, fontsize=7, loc="best")
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    fig.savefig(OUT / "runx1_runx1t1_composition.png", dpi=180)
    fig.savefig(OUT / "runx1_runx1t1_composition.pdf")
    plt.close(fig)


def main() -> None:
    sc, donors = single_cell_effects()
    bulk = bulk_effects()
    result = sc.merge(bulk, on="lineage")
    cosine = float(np.dot(result.sc_effect, result.bulk_effect) /
                   (np.linalg.norm(result.sc_effect) * np.linalg.norm(result.bulk_effect)))
    result.to_csv(OUT / "runx1_runx1t1_composition.csv", index=False)
    donors.to_csv(OUT / "runx1_runx1t1_donor_composition.csv", index=False)
    summary = dict(subtype=FUSION, n_sc_carriers=int(result.n_carriers.iloc[0]),
                   n_sc_controls=int(result.n_controls.iloc[0]),
                   n_bulk_carriers=int(result.bulk_n_carriers.iloc[0]),
                   broad_effect_cosine_similarity=cosine,
                   dominant_sc_enrichment=result.loc[result.sc_effect.idxmax(), "lineage"],
                   dominant_bulk_enrichment=result.loc[result.bulk_effect.idxmax(), "lineage"])
    (OUT / "runx1_runx1t1_summary.json").write_text(json.dumps(summary, indent=2))
    make_figure(result)
    print(result.round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
