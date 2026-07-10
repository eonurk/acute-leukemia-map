"""Harmonized RNA-value and residual-program analyses for the Distill story.

The existing page called the expression increment "cell intrinsic" but did not
show uncertainty, measurement cost, or the genes that remain after removing
composition. This script uses the exact merged-35 InstaPrism composition and the
same held-out lesion framework to produce those missing analyses.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
MAP = HERE.parent
ROOT = MAP.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(MAP))
sys.path.insert(0, str(ROOT / "src"))
import merged35 as MG  # noqa: E402
import natfig as NF  # noqa: E402
from bulk_matrix import load_expanded_symbol_counts  # noqa: E402
import lesions as L, quantize as Q, mi_select as MIS, validate as V  # noqa: E402

NF.apply()
RNG = np.random.default_rng(20260710)
SIZES = [1, 2, 4, 8, 15]
NLEV = 4
PREFILTER = 8000
POOL = 400
COL = {"AML entity": NF.BLUE, "MDR mutation": NF.VERM, "MDS cytogenetics": NF.GREEN,
       "B-ALL subtype": NF.PURPLE, "T-ALL subtype": "#7D5BA6"}
SEX = {"XIST", "TSIX", "RPS4Y1", "DDX3Y", "KDM5D", "UTY", "ZFY", "EIF1AY", "TMSB4Y", "USP9Y"}
CELL_CYCLE = {"MKI67", "TOP2A", "PCNA", "CDK1", "CCNB1", "CCNB2", "UBE2C", "BIRC5", "TYMS",
              "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "MCM7", "CENPF", "NUSAP1", "CDC20"}


def logit_auc(Xtr, ytr, Xte, yte):
    model = LogisticRegression(max_iter=300, class_weight="balanced").fit(Xtr, ytr)
    return float(roc_auc_score(yte, model.predict_proba(Xte)[:, 1]))


def load_inputs():
    print("loading pan-leukemia expression matrix ...", flush=True)
    meta = MG.meta()
    theta = MG.theta("InstaPrism")
    rows = pd.read_csv(HERE / "method_comparison" / "aberration_rows.csv")
    rows = rows[rows["name"] != "T-ALL"].reset_index(drop=True)
    rows["samples"] = rows["samples"].apply(ast.literal_eval)
    counts = load_expanded_symbol_counts()
    samples = [s for s in meta.index if s in theta.index and s in counts.columns]
    genes = counts.index.astype(str).to_numpy()
    raw = counts[samples].to_numpy(np.float32).T
    del counts
    meta = meta.reindex(samples)
    theta = theta.reindex(samples)
    subgroup = np.where(meta["lineage"].astype(str) == "AML", "AML",
                        np.where(meta["aberration"].astype(str) == "T-ALL", "TALL", "BALL"))
    label_meta = L.load_labels().set_index("sample_id")
    cohort = np.array([str(label_meta.loc[s, "cohort"]) if s in label_meta.index else
                       ("StJude" if str(meta.loc[s, "source"]) == "StJude" else "GSE227832")
                       for s in samples])
    print(f"loaded {len(samples):,} samples x {len(genes):,} genes", flush=True)
    return dict(meta=meta, theta=theta, rows=rows, samples=np.asarray(samples), genes=genes,
                raw=raw, subgroup=subgroup, cohort=cohort)


def make_fold_cache(Xlog, subgroup, cohort):
    cache = {}
    for group in ["AML", "BALL", "TALL"]:
        idx = np.where(subgroup == group)[0]
        if group == "AML":
            splits = [(idx[cohort[idx] != c], idx[cohort[idx] == c]) for c in np.unique(cohort[idx])]
        else:
            kf = KFold(5, shuffle=True, random_state=0)
            splits = [(idx[tr], idx[te]) for tr, te in kf.split(idx)]
        cached = []
        for fold, (tr, te) in enumerate(splits):
            top = np.argsort(Xlog[tr].var(axis=0))[::-1][:PREFILTER]
            q = Q.QuantileQuantizer(2).fit(Xlog[tr][:, top])
            cached.append(dict(fold=fold, train=tr, test=te, top=top,
                               qtrain=q.transform(Xlog[tr][:, top]),
                               qtest=q.transform(Xlog[te][:, top])))
        cache[group] = cached
    return cache


def bootstrap_fraction(comp, both, n_boot=20_000):
    comp, both = np.asarray(comp, float), np.asarray(both, float)
    n = len(comp)
    vals = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        mc, mb = comp[idx].mean(), both[idx].mean()
        vals.append(np.clip(1 - (mc - 0.5) / max(mb - 0.5, 1e-6), 0, 1))
    return tuple(np.quantile(vals, [0.025, 0.975]).astype(float))


def harmonized_rna_value(data):
    samples, genes, raw = data["samples"], data["genes"], data["raw"]
    theta, rows = data["theta"], data["rows"]
    subgroup, cohort = data["subgroup"], data["cohort"]
    Xlog = np.log1p(raw)
    cache = make_fold_cache(Xlog, subgroup, cohort)
    sample_pos = {s: i for i, s in enumerate(samples)}
    out, fold_rows = [], []
    for ri, row in enumerate(rows.itertuples(), start=1):
        carriers = np.array([sample_pos[s] for s in row.samples if s in sample_pos], int)
        if len(carriers) < 8:
            continue
        group = subgroup[carriers[0]]
        y = np.zeros(len(samples), int)
        y[carriers] = 1
        fold_scores = []
        selected_genes = []
        for item in cache[group]:
            tr, te = item["train"], item["test"]
            ytr, yte = y[tr], y[te]
            if yte.sum() == 0 or ytr.sum() < 2 or (yte == 0).sum() == 0:
                continue
            comp_tr = theta.iloc[tr].to_numpy(float)
            comp_te = theta.iloc[te].to_numpy(float)
            keep = comp_tr.std(axis=0) > 1e-8
            sc = StandardScaler().fit(comp_tr[:, keep])
            ctr, cte = sc.transform(comp_tr[:, keep]), sc.transform(comp_te[:, keep])
            auc_comp = logit_auc(ctr, ytr, cte, yte)
            cols = MIS.forward_select(item["qtrain"], ytr, NLEV, "cmim", n_select=max(SIZES), pool_size=POOL)
            selected_genes.extend(genes[item["top"][cols]].tolist())
            rec = dict(lesion=row.name, group=group, fold=item["fold"], auc_comp=auc_comp)
            for size in SIZES:
                use = cols[:size]
                etr = V.onehot(item["qtrain"][:, use], NLEV)
                ete = V.onehot(item["qtest"][:, use], NLEV)
                rec[f"auc_{size}g"] = logit_auc(np.hstack([ctr, etr]), ytr,
                                                np.hstack([cte, ete]), yte)
            fold_scores.append(rec)
            fold_rows.append(rec)
        if not fold_scores:
            continue
        d = pd.DataFrame(fold_scores)
        mc = float(d.auc_comp.mean())
        means = {size: float(d[f"auc_{size}g"].mean()) for size in SIZES}
        gains = {size: means[size] - mc for size in SIZES}
        max_gain = max(0.0, max(gains.values()))
        if max_gain < 0.02:
            min_genes = 0
        else:
            min_genes = next((size for size in SIZES if gains[size] >= 0.8 * max_gain), max(SIZES))
        mb = means[max(SIZES)]
        frac = float(np.clip(1 - (mc - 0.5) / max(mb - 0.5, 1e-6), 0, 1))
        ci_lo, ci_hi = bootstrap_fraction(d.auc_comp, d[f"auc_{max(SIZES)}g"])
        common_genes = [g for g, _ in Counter(selected_genes).most_common(max(1, min_genes))] if min_genes else []
        out.append(dict(lesion=row.name, group=group, tier=row.tier, n=int(row.n), folds=len(d),
                        auc_comp=mc, auc_expression=mb, rna_gain_15g=mb - mc,
                        max_rna_gain=max_gain, min_genes_80pct=min_genes,
                        intrinsic_fraction=frac, ci_low=ci_lo, ci_high=ci_hi,
                        candidate_genes=";".join(common_genes),
                        **{f"auc_{size}g": means[size] for size in SIZES}))
        print(f"[{ri:02d}/{len(rows)}] {row.name:20s} comp={mc:.2f} +RNA={max_gain:+.2f} "
              f"cost={min_genes or 'redundant'}g intrinsic={frac:.0%}", flush=True)
    result = pd.DataFrame(out).sort_values("intrinsic_fraction")
    folds = pd.DataFrame(fold_rows)
    result.to_csv(HERE / "story_harmonized_rna_value.csv", index=False)
    folds.to_csv(HERE / "story_harmonized_rna_value_folds.csv", index=False)
    make_rna_value_figure(result)
    return result


def make_rna_value_figure(df):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.1))
    ax = axes[0]
    for tier, part in df.groupby("tier"):
        sizes = 24 + 5 * np.sqrt(part.n)
        ax.scatter(part.auc_comp, part.max_rna_gain, s=sizes, color=COL.get(tier, NF.MUTED),
                   label=tier, alpha=0.82, edgecolors="white", linewidths=0.5)
    label = pd.concat([df.nlargest(6, "max_rna_gain"), df.nsmallest(3, "auc_comp")]).drop_duplicates("lesion")
    for row in label.itertuples():
        ax.annotate(row.lesion, (row.auc_comp, row.max_rna_gain), xytext=(3, 3),
                    textcoords="offset points", fontsize=6.2)
    ax.axhline(0.02, color=NF.MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.set(xlabel="held-out AUC from cell-state composition", ylabel="maximum held-out AUC gained by RNA",
           xlim=(0.47, 1.02))
    ax.set_title("Where does RNA earn its measurement cost?", fontsize=9.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=6.2, loc="upper right")
    ax.grid(alpha=0.18)
    NF.despine(ax)

    # Keep the hero panel away from the small-n / below-chance rails. Those
    # estimates remain in the CSV and stability figure, but are not presented
    # as assay-design recommendations.
    eligible = df[(df.n >= 15) & (df.auc_comp >= 0.5)]
    top = eligible.nlargest(12, "max_rna_gain").sort_values("max_rna_gain")
    y = np.arange(len(top))
    axes[1].barh(y, top.auc_comp - 0.5, left=0.5, color="#B7B7B7", height=0.72)
    axes[1].barh(y, top.max_rna_gain, left=top.auc_comp, color=[COL.get(t, NF.MUTED) for t in top.tier], height=0.72)
    for yi, row in enumerate(top.itertuples()):
        cost = "RNA-redundant" if row.min_genes_80pct == 0 else f"{row.min_genes_80pct} genes"
        axes[1].text(min(1.005, row.auc_comp + row.max_rna_gain + 0.008), yi, cost, va="center", fontsize=6.2)
    axes[1].set_yticks(y, top.lesion, fontsize=7)
    axes[1].set_xlim(0.5, 1.07)
    axes[1].set_xlabel("held-out lesion-detection AUC")
    axes[1].set_title("Highest-value RNA complements\ngrey = state · colour = added expression",
                      fontsize=9.5, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.18)
    NF.despine(axes[1])
    fig.suptitle("Harmonized assay-value analysis: one composition, one validation scheme",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(HERE / "figure_harmonized_rna_value.png")
    fig.savefig(HERE / "figure_harmonized_rna_value.pdf")
    plt.close(fig)


def is_technical(gene):
    return bool(re.match(r"^(RPL|RPS|MT-)", gene)) or gene in SEX or gene in CELL_CYCLE


def reference_markers():
    z = np.load(MAP / "reference_merged_fine.npz", allow_pickle=True)
    sig = np.log1p(z["sig"].astype(float))
    genes = z["genes"].astype(str)
    spec = (sig - sig.mean(axis=1, keepdims=True)) / (sig.std(axis=1, keepdims=True) + 1e-6)
    markers = set()
    for j in range(spec.shape[1]):
        markers.update(genes[np.argsort(spec[:, j])[-20:]].tolist())
    return markers


def residual_programs(data, value):
    raw, genes = data["raw"], data["genes"]
    lib = np.maximum(raw.sum(axis=1, keepdims=True), 1.0)
    logcpm = np.log1p(raw / lib * 1e6).astype(np.float32)
    expressed = (raw > 0).mean(axis=0) >= 0.05
    var = logcpm.var(axis=0)
    keep = np.where(expressed)[0]
    keep = keep[np.argsort(var[keep])[::-1][:8000]]
    X = logcpm[:, keep]
    gnames = genes[keep]
    residual = np.zeros_like(X, dtype=np.float32)
    for group in ["AML", "BALL", "TALL"]:
        idx = np.where(data["subgroup"] == group)[0]
        comp = StandardScaler().fit_transform(data["theta"].iloc[idx].to_numpy(float))
        pcs = PCA(n_components=min(12, len(idx) - 1), random_state=0).fit_transform(comp)
        batch = pd.get_dummies(data["cohort"][idx], drop_first=True, dtype=float).to_numpy()
        design = np.column_stack([np.ones(len(idx)), pcs, batch])
        penalty = np.eye(design.shape[1]) * 5.0
        penalty[0, 0] = 0.0
        beta = np.linalg.solve(design.T @ design + penalty, design.T @ X[idx])
        residual[idx] = X[idx] - design @ beta
    sample_pos = {s: i for i, s in enumerate(data["samples"])}
    effects, summaries, top_rows = {}, [], []
    state_markers = reference_markers()
    value_map = value.set_index("lesion")
    for row in data["rows"].itertuples():
        carriers = np.array([sample_pos[s] for s in row.samples if s in sample_pos], int)
        if len(carriers) < 8:
            continue
        group = data["subgroup"][carriers[0]]
        universe = np.where(data["subgroup"] == group)[0]
        bg = np.setdiff1d(universe, carriers)
        pooled = residual[universe].std(axis=0) + 1e-4
        effect = (residual[carriers].mean(axis=0) - residual[bg].mean(axis=0)) / pooled
        effects[row.name] = effect
        order = np.argsort(np.abs(effect))[::-1]
        top50 = order[:50]
        tech = np.mean([is_technical(g) for g in gnames[top50]])
        marker = np.mean([g in state_markers for g in gnames[top50]])
        # Nested cross-cohort audit: select the top residual genes on all other
        # cohorts, then score their effect direction in the held-out cohort.
        # This avoids using the evaluated cohort to choose the genes.
        agreements = []
        for c in np.unique(data["cohort"][universe]):
            test_u = universe[data["cohort"][universe] == c]
            test_car = np.intersect1d(test_u, carriers)
            test_bg = np.setdiff1d(test_u, carriers)
            train_u = universe[data["cohort"][universe] != c]
            train_car = np.intersect1d(train_u, carriers)
            train_bg = np.setdiff1d(train_u, carriers)
            if min(len(test_car), len(train_car)) < 3 or min(len(test_bg), len(train_bg)) < 10:
                continue
            train_effect = (residual[train_car].mean(axis=0) - residual[train_bg].mean(axis=0)) / pooled
            test_effect = (residual[test_car].mean(axis=0) - residual[test_bg].mean(axis=0)) / pooled
            train_top = np.argsort(np.abs(train_effect))[::-1][:50]
            agreements.append(np.mean(np.sign(train_effect[train_top]) == np.sign(test_effect[train_top])))
        agreement = float(np.mean(agreements)) if agreements else np.nan
        summaries.append(dict(lesion=row.name, tier=row.tier, n=int(row.n), group=group,
                              intrinsic_fraction=float(value_map.loc[row.name, "intrinsic_fraction"])
                              if row.name in value_map.index else np.nan,
                              top50_technical_fraction=tech, top50_state_marker_fraction=marker,
                              cross_cohort_sign_agreement=agreement, eligible_cohort_pairs=len(agreements)))
        for rank, j in enumerate(order[:50], start=1):
            top_rows.append(dict(lesion=row.name, rank=rank, gene=gnames[j], effect=effect[j],
                                 technical=is_technical(gnames[j]), state_marker=gnames[j] in state_markers))
    pd.DataFrame(summaries).to_csv(HERE / "story_residual_program_summary.csv", index=False)
    pd.DataFrame(top_rows).to_csv(HERE / "story_residual_program_topgenes.csv", index=False)
    make_residual_figure(effects, gnames, pd.DataFrame(summaries))


def make_residual_figure(effects, genes, summary):
    preferred = ["PML-RARA", "RUNX1-RUNX1T1", "NPM1", "KMT2A", "ASXL1", "STAG2", "U2AF1",
                 "SF3B1", "del(5q)", "iAMP21", "T-ALL TLX3"]
    lesions = [x for x in preferred if x in effects]
    technical = np.array([is_technical(g) for g in genes])
    gene_idx = []
    for lesion in lesions:
        order = np.argsort(np.abs(effects[lesion]))[::-1]
        order = [j for j in order if not technical[j]][:3]
        gene_idx.extend(order)
    gene_idx = list(dict.fromkeys(gene_idx))
    matrix = np.vstack([effects[l][gene_idx] for l in lesions]).T
    if len(gene_idx) > 2:
        gene_order = leaves_list(linkage(pdist(matrix), method="average"))
        matrix = matrix[gene_order]
        gene_idx = [gene_idx[i] for i in gene_order]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 7.2), gridspec_kw={"width_ratios": [1.55, 1]})
    im = axes[0].imshow(np.clip(matrix, -2.5, 2.5), aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    axes[0].set_xticks(np.arange(len(lesions)), lesions, rotation=55, ha="right", fontsize=7)
    axes[0].set_yticks(np.arange(len(gene_idx)), genes[gene_idx], fontsize=6.4)
    axes[0].set_title("Residual expression fingerprints\nafter removing composition and cohort", fontsize=9.5, fontweight="bold")
    cb = fig.colorbar(im, ax=axes[0], fraction=0.025, pad=0.02)
    cb.set_label("standardized residual effect", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    s = summary.set_index("lesion").reindex(lesions)
    y = np.arange(len(lesions))
    agreement = s.cross_cohort_sign_agreement.to_numpy(float)
    ok = np.isfinite(agreement)
    axes[1].barh(y[ok], agreement[ok] - 0.5, left=0.5, height=0.54, color=NF.BLUE, alpha=0.82,
                 label="cross-cohort sign agreement")
    axes[1].axvline(0.5, color=NF.MUTED, ls=(0, (3, 3)), lw=0.8)
    for yi, row in enumerate(s.itertuples()):
        control = row.top50_technical_fraction + row.top50_state_marker_fraction
        if np.isfinite(row.cross_cohort_sign_agreement):
            axes[1].text(row.cross_cohort_sign_agreement + 0.008, yi,
                         f"{row.cross_cohort_sign_agreement:.0%} · controls {control:.0%}",
                         va="center", fontsize=6.1)
        else:
            axes[1].text(0.52, yi, f"single cohort · controls {control:.0%}", va="center",
                         fontsize=6.1, color=NF.MUTED)
    axes[1].set_yticks(y, lesions, fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.5, 1.13)
    axes[1].set_xlabel("sign agreement among top residual genes")
    axes[1].set_title("Replication and negative-control audit", fontsize=9.5, fontweight="bold")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    axes[1].grid(axis="x", alpha=0.18)
    NF.despine(axes[1])
    fig.suptitle("What remains after differentiation state is removed?", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(HERE / "figure_residual_programs.png")
    fig.savefig(HERE / "figure_residual_programs.pdf")
    plt.close(fig)


def main():
    data = load_inputs()
    value = harmonized_rna_value(data)
    residual_programs(data, value)
    print("wrote harmonized RNA-value and residual-program outputs", flush=True)


if __name__ == "__main__":
    main()
