"""
GoT-Splice SF3B1: within-cell-type MUT-vs-WT on SPLICE JUNCTIONS.
Same design as the gene-expression test, but on intron junctions (jx.counts) —
where an SF3B1 (splicing factor) intrinsic effect is expected to live even if
gene expression showed none.

Streaming pseudobulk: per sample, sum junction counts over cells in each
(celltype, genotype) group via chunked matmul against a cell->group indicator.
"""
import json, sys
from pathlib import Path

import numpy as np, pandas as pd, glob, os, re
from scipy import stats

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

jxf={}
for f in glob.glob(str(RAW / "*.jx.counts.tsv.gz")):
    smp=re.search(r"_([A-Z0-9]+)\.jx",os.path.basename(f)).group(1)
    if smp.startswith("MDS"): jxf[smp]=f
MDS=sorted(jxf)
print("MDS jx samples:",MDS)
MINCELL=20

def sample_pseudobulk(smp):
    f=jxf[smp]
    header=pd.read_csv(f,sep=r"\s+",nrows=0)
    bcs=list(header.columns)[1:]                    # drop 'intron_junction' label; keep barcode order
    gm=g[g["sample"]==smp].copy()
    gm["grp"]=gm["CellType"].astype(str)+"|"+gm["Genotype"]
    keep=gm.groupby("grp")["bc"].transform("size")>=MINCELL
    gm=gm[keep]
    grps=sorted(gm["grp"].unique())
    if not grps: return None,None
    gidx={gp:i for i,gp in enumerate(grps)}
    bc2g={b:gidx[gp] for b,gp in zip(gm["bc"],gm["grp"])}
    # indicator: cells(in header order) x groups
    ind=np.zeros((len(bcs),len(grps)),dtype=np.float32)
    for j,b in enumerate(bcs):
        gi=bc2g.get(b.replace("-1",""),None)
        if gi is not None: ind[j,gi]=1.0
    parts=[]; idxs=[]
    for chunk in pd.read_csv(f,sep=r"\s+",index_col=0,chunksize=40000):
        V=chunk.values.astype(np.float32)          # junctions x cells
        parts.append(V@ind); idxs.append(chunk.index.values)
    PB=pd.DataFrame(np.vstack(parts),index=np.concatenate(idxs),columns=grps)
    ncell=gm.groupby("grp").size()
    return PB, ncell

# build per-sample pseudobulk (junction x group)
PBs={}; NC={}
for smp in MDS:
    print("  pseudobulking",smp,"...",flush=True)
    PB,nc=sample_pseudobulk(smp)
    if PB is not None: PBs[smp]=PB; NC[smp]=nc
print("done pseudobulk")

# collect all cell types present with MUT & WT in >=3 patients
def has(smp,ct,geno): return (PBs.get(smp) is not None) and (f"{ct}|{geno}" in PBs[smp].columns)
cts=set()
for smp in PBs:
    for c in PBs[smp].columns: cts.add(c.split("|")[0])

rows=[]; details={}
for ct in sorted(cts):
    pats=[s for s in PBs if has(s,ct,"MUT") and has(s,ct,"WT")]
    if len(pats)<3: continue
    # align junctions across patients; paired MUT-WT on junction-CPM (log)
    M=pd.DataFrame({p:PBs[p][f"{ct}|MUT"] for p in pats})
    W=pd.DataFrame({p:PBs[p][f"{ct}|WT"]  for p in pats})
    M,W=M.align(W,join="inner")
    def lcpm(df): return np.log2(df/df.sum(0)*1e6+1)
    Ml,Wl=lcpm(M),lcpm(W)
    expressed=((M.sum(1)>=10) & (((Ml>0.5)|(Wl>0.5)).mean(1)>0.5))
    Ml,Wl=Ml[expressed],Wl[expressed]
    diff=(Ml-Wl)
    t,p=stats.ttest_1samp(diff.values,0,axis=1)
    p=np.nan_to_num(p,nan=1.0)
    order_p=np.argsort(p); ranked=p[order_p]*len(p)/(np.arange(len(p))+1)
    bh=np.minimum.accumulate(ranked[::-1])[::-1]; fdr=np.empty_like(bh); fdr[order_p]=np.minimum(bh,1)
    eff=diff.mean(1).values
    ncell=int(sum(NC[p].get(f"{ct}|MUT",0)+NC[p].get(f"{ct}|WT",0) for p in pats))
    rows.append(dict(celltype=ct,n_patients=len(pats),n_junctions=int(expressed.sum()),
                     n_bonf05=int((p*len(p)<0.05).sum()), n_fdr10=int((fdr<0.1).sum()),
                     n_nomP01=int((p<0.01).sum()), min_p=float(p.min()), n_cells=ncell))
    dd=pd.DataFrame({"junction":diff.index,"log2FC":eff,"p":p,"fdr":fdr}).sort_values("fdr")
    details[ct]=dd
    if ct in ("EP","MEP","HSPC","MkP"):
        print(f"\n{ct}: top MUT-vs-WT junctions (log2FC, fdr):")
        for _,r in dd.head(10).iterrows(): print(f"    {r['junction']:28s} {r['log2FC']:+.2f}  fdr={r['fdr']:.1e}")

res=pd.DataFrame(rows).sort_values("n_cells",ascending=False)
print("\n=== Within-cell-type SF3B1 MUT-vs-WT: SPLICE JUNCTIONS (paired) ===")
print(res.to_string(index=False))
res.to_csv(OUT / "within_celltype_junctions.csv",index=False)
for ct,dd in details.items():
    dd.head(500).to_csv(OUT / f"jx_top_{ct}.csv",index=False)
summary = {
    "assay": "splice_junctions",
    "design": "paired mutant-vs-WT pseudobulk within patient and cell type",
    "min_cells_per_pseudobulk": MINCELL,
    "celltypes_tested": int(len(res)),
    "patients_per_celltype": {r.celltype: int(r.n_patients) for r in res.itertuples()},
    "significant_fdr10_total": int(res.n_fdr10.sum()),
    "significant_bonferroni05_total": int(res.n_bonf05.sum()),
    "significant_by_celltype": {r.celltype: int(r.n_fdr10) for r in res.itertuples()},
}
(OUT / "junction_summary.json").write_text(json.dumps(summary, indent=2))
print(f"\nsaved outputs to {OUT}")
