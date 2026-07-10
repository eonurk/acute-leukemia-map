"""
GoT-Splice SF3B1: within-cell-type mutant-vs-WT differential (the cell-intrinsic residual).

Design: SF3B1 genotype is called PER CELL, so for each patient we can compare
MUT vs WT cells *of the same cell type* -> controls composition, patient, and batch
simultaneously. Pseudobulk per (sample, celltype, genotype), then PAIRED test
across patients within each cell type.
"""
import json, sys
from pathlib import Path

import numpy as np, pandas as pd, scipy.io, glob, os, re
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paths import GOT_SF3B1, require  # noqa: E402

D = require(GOT_SF3B1)
RAW = require(D / "raw")
OUT = ROOT / "single_cell" / "results" / "sf3b1"
OUT.mkdir(parents=True, exist_ok=True)
g=pd.read_parquet(require(D / "sf3b1_genotypes_allcells.parquet"))
g["bc"]=g["barcode"].str.replace(r"-1$","",regex=True)
g=g[g["Genotype"].isin(["MUT","WT"])]

# map sample -> its 10x matrix file stem
mats={}
for f in glob.glob(str(RAW / "*.matrix.mtx.gz")):
    if ".ADT." in os.path.basename(f): continue          # skip CITE-seq protein matrices
    smp=re.search(r"_([A-Z0-9]+)\.matrix",os.path.basename(f)).group(1)
    mats[smp]=f
MDS=[s for s in g["sample"].unique() if s.startswith("MDS") and s in mats]
print("MDS samples with matrices:",sorted(MDS))

# ---- build pseudobulk: sum counts over cells in each (sample, celltype, genotype) ----
pb={}   # (sample,celltype,geno) -> (pd.Series counts indexed by Ensembl, n_cells)
ens2sym={}
for smp in sorted(MDS):
    stem=mats[smp].replace(".matrix.mtx.gz","")
    M=scipy.io.mmread(mats[smp]).tocsc()          # genes x cells
    bc=pd.read_csv(stem+".barcodes.tsv.gz",header=None)[0].str.replace(r"-1$","",regex=True)
    feat=pd.read_csv(stem+".features.tsv.gz",sep="\t",header=None)
    ens2sym.update(dict(zip(feat[0],feat[1])))
    bc_idx={b:i for i,b in enumerate(bc)}
    gm=g[g["sample"]==smp]
    for (ct,geno),sub in gm.groupby(["CellType","Genotype"]):
        cols=[bc_idx[b] for b in sub["bc"] if b in bc_idx]
        if len(cols)<20: continue                  # need >=20 cells for a stable pseudobulk
        v=np.asarray(M[:,cols].sum(1)).ravel()
        pb[(smp,ct,geno)]=(pd.Series(v,index=feat[0].values), len(cols))
print("pseudobulk profiles:",len(pb))

def logcpm(s): return np.log2(s/ s.sum()*1e6 + 1)

# ---- within each cell type: paired MUT vs WT across patients ----
cts=pd.Series([k[1] for k in pb]).value_counts()
rows=[]
for ct in cts.index:
    pats=sorted({k[0] for k in pb if k[1]==ct and (k[0],ct,"MUT") in pb and (k[0],ct,"WT") in pb})
    if len(pats)<3: continue
    MUT=pd.DataFrame({p:logcpm(pb[(p,ct,"MUT")][0]) for p in pats})   # genes x patients (aligned)
    WT =pd.DataFrame({p:logcpm(pb[(p,ct,"WT")][0])  for p in pats})
    MUT,WT=MUT.align(WT,join="inner")
    expressed=((MUT>1)|(WT>1)).mean(1)>0.5
    diff=(MUT-WT).loc[expressed]                    # paired within-patient MUT-WT, genes x patients
    t,p=stats.ttest_1samp(diff.values,0,axis=1)
    q=np.minimum(p*len(diff),1); eff=diff.mean(1).values
    # BH-FDR
    order_p=np.argsort(p); ranked=p[order_p]*len(p)/(np.arange(len(p))+1)
    bh=np.minimum.accumulate(ranked[::-1])[::-1]; fdr=np.empty_like(bh); fdr[order_p]=np.minimum(bh,1)
    ncells=int(sum(pb[(pp,ct,gg)][1] for pp in pats for gg in ["MUT","WT"]))
    rows.append(dict(celltype=ct,n_patients=len(pats),n_genes=int(expressed.sum()),
                     n_bonf05=int((q<0.05).sum()), n_fdr10=int((fdr<0.1).sum()),
                     n_nomP01=int((p<0.01).sum()), min_p=float(np.nanmin(p)), n_cells=ncells))
    if ct in ("EP","MEP","HSPC","Mat_Mono"):
        order=np.argsort(-np.abs(eff))[:12]; gid=diff.index.values
        print(f"\n{ct}: top intrinsic MUT-vs-WT genes (log2FC, q):")
        for o in order: print(f"    {ens2sym.get(gid[o],gid[o]):12s} {eff[o]:+.2f}  q={q[o]:.1e}")

res=pd.DataFrame(rows).sort_values("n_cells",ascending=False)
print("\n=== Within-cell-type SF3B1 MUT-vs-WT intrinsic residual (paired across patients) ===")
print(res.to_string(index=False))
res.to_csv(OUT / "within_celltype_residual.csv",index=False)
summary = {
    "assay": "gene_expression",
    "design": "paired mutant-vs-WT pseudobulk within patient and cell type",
    "min_cells_per_pseudobulk": 20,
    "celltypes_tested": int(len(res)),
    "patients_per_celltype": {r.celltype: int(r.n_patients) for r in res.itertuples()},
    "significant_fdr10_total": int(res.n_fdr10.sum()),
    "significant_bonferroni05_total": int(res.n_bonf05.sum()),
}
(OUT / "gene_expression_summary.json").write_text(json.dumps(summary, indent=2))

# barplot
fig,ax=plt.subplots(figsize=(9,5))
r=res[res.n_patients>=3].sort_values("n_fdr10")
ax.barh(r["celltype"],r["n_fdr10"],color="#c0392b")
for i,(_,row) in enumerate(r.iterrows()):
    ax.text(row["n_fdr10"]+0.1,i,f'{row["n_fdr10"]} FDR<0.1 / {row["n_genes"]} ({row["n_patients"]}pt, {row["n_cells"]}c, min p={row["min_p"]:.0e})',va="center",fontsize=8)
ax.set_xlabel("# genes MUT≠WT within cell type (paired, FDR<0.1)"); ax.set_title("SF3B1 cell-intrinsic gene-expression residual by cell type (GoT-Splice)")
plt.tight_layout(); plt.savefig(OUT / "within_celltype_residual.png",dpi=150)
print(f"\nsaved outputs to {OUT}")
