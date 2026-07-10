"""BULK analog of the composition-vs-intrinsic variance partition (AMLmap, ~1224 samples).

Bulk gives only the mixture E, not per-sample cell-type profiles, so the split is
REGRESSION-based: regress each gene's logCPM on the 7 van-Galen differentiation-state
scores (the composition basis) -> fitted Ehat (composition-explained) + residual R.
Then per driver:  dE = dEhat + dR ;  frac_comp=<dE,dEhat>/<dE,dE>, frac_intr=<dE,dR>/<dE,dE>.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import RNASEQ
AML = str(RNASEQ / "AML")
OUT=AML+"/scAtlas_decomposition"

meta=pd.read_csv(AML+"/meta.csv").set_index("sample_id")
sc=pd.read_csv(AML+"/scores.csv").set_index("sample_id")
ab=pd.read_csv(AML+"/aberrations/aberrations_oh.csv",index_col=0)
cnt=pd.read_parquet(AML+"/../combined_final_counts.parquet").set_index("Gene")

samples=[s for s in sc.index if s in cnt.columns and s in ab.index]
print("samples:",len(samples))
E=cnt[samples].values.astype(float)                    # genes x samples (counts)
E=np.log2(E/E.sum(0,keepdims=True)*1e6+1)              # logCPM
genes=cnt.index.values
expr=(E>1).mean(1)>0.3; E=E[expr]; genes=genes[expr]
print("genes:",E.shape[0])

# composition basis = 7 differentiation-state scores (+ intercept)
S=sc.loc[samples,["HSC-like score","Progenitor-like score","GMP-like score",
 "Promonocyte-like score","Monocyte-like score","cDC-like score","CD8+ T-cell & NK cell score"]].values
S=np.column_stack([np.ones(len(samples)),S])
H=S@np.linalg.pinv(S.T@S)@S.T                          # hat matrix (samples x samples)
Ehat=E@H.T                                             # composition-explained logCPM
R=E-Ehat                                               # intrinsic residual

hv=np.argsort(-E.var(1))[:2000]; hvmask=np.zeros(E.shape[0],bool); hvmask[hv]=True

def frac(pos_mask,mask):
    p=pos_mask; n=~pos_mask
    dE=E[:,p].mean(1)-E[:,n].mean(1)
    dEh=Ehat[:,p].mean(1)-Ehat[:,n].mean(1)
    dR=R[:,p].mean(1)-R[:,n].mean(1)
    m=mask; den=np.dot(dE[m],dE[m])
    return (np.dot(dE[m],dEh[m])/den, np.dot(dE[m],dR[m])/den, np.linalg.norm(dE[m]))

sidx=pd.Index(samples)
# gene-level mutation drivers (aberrations one-hot); IDH1/IDH2 too few in this one-hot -> skip
mutdrv=["NPM1","FLT3","DNMT3A","TET2","RUNX1","TP53","CEBPA","ASXL1","KIT","NRAS","KRAS","PTPN11","SRSF2","U2AF1","WT1"]
# fusion/class drivers from WHO_2022
fusion={"RUNX1-RUNX1T1":"RUNX1-RUNX1T1","CBFB-MYH11":"CBFB-MYH11","KMT2A-r":"KMT2A","PML-RARA":"PML-RARA","NUP98":"NUP98"}

rows=[]
for g in mutdrv:
    pos=ab.loc[samples,g].values.astype(bool)
    if pos.sum()<10: continue
    fc,fi,nE=frac(pos,hvmask); fce,fie,_=frac(pos,np.ones(E.shape[0],bool))
    rows.append(dict(driver=g,kind="mutation",n_pos=int(pos.sum()),
        frac_comp=round(fc,2),frac_intr=round(fi,2),frac_comp_allgenes=round(fce,2),dE_norm=round(nE,1)))
who=meta.loc[samples,"WHO_2022"].astype(str).values
for lab,cls in fusion.items():
    pos=(who==cls)
    if pos.sum()<10: continue
    fc,fi,nE=frac(pos,hvmask); fce,fie,_=frac(pos,np.ones(E.shape[0],bool))
    rows.append(dict(driver=lab,kind="fusion",n_pos=int(pos.sum()),
        frac_comp=round(fc,2),frac_intr=round(fi,2),frac_comp_allgenes=round(fce,2),dE_norm=round(nE,1)))

res=pd.DataFrame(rows).sort_values("frac_intr")
pd.set_option("display.width",200)
print("\n=== BULK variance partition (AMLmap, regression on differentiation-state scores) ===")
print(res.to_string(index=False))
res.to_csv(OUT+"/bulk_variance_partition.csv",index=False)

# compare to single-cell partition
try:
    sc_res=pd.read_csv(OUT+"/variance_partition.csv")[["driver","frac_comp","n_pos"]].rename(
        columns={"frac_comp":"sc_frac_comp","n_pos":"sc_n"})
    cmp=res.merge(sc_res,on="driver",how="inner")
    if len(cmp):
        r=np.corrcoef(cmp["frac_comp"],cmp["sc_frac_comp"])[0,1]
        print(f"\nBulk vs single-cell frac_comp: n={len(cmp)} shared drivers, Pearson r={r:.2f}")
        print(cmp[["driver","frac_comp","sc_frac_comp","n_pos","sc_n"]].to_string(index=False))
except Exception as e: print("compare skipped",e)

r=res.sort_values("frac_intr")
fig,ax=plt.subplots(figsize=(9,8)); y=np.arange(len(r))
col=["#d95f0e" if k=="fusion" else "#2c7fb8" for k in r["kind"]]
ax.barh(y,r["frac_comp"],color="#2c7fb8",label="compositional")
ax.barh(y,r["frac_intr"],left=r["frac_comp"],color="#d95f0e",label="cell-intrinsic (residual)")
ax.set_yticks(y); ax.set_yticklabels(r["driver"]+"  (n="+r["n_pos"].astype(str)+")")
ax.axvline(0.5,color="k",ls="--",lw=.8); ax.set_xlim(0,1)
ax.set_xlabel("fraction of bulk expression change (HVG)")
ax.set_title("BULK composition vs intrinsic partition (AMLmap, n=%d)"%len(samples))
ax.legend(loc="lower right"); plt.tight_layout(); plt.savefig(OUT+"/bulk_variance_partition.png",dpi=130)
print("\nsaved bulk_variance_partition.csv + .png")
