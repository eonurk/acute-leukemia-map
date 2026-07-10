"""Exact variance partition per driver: fraction of the mut+ vs mut- bulk
expression change explained by COMPOSITION vs INTRINSIC (within-cell-type) change.

Mixture (linear CPM):  E(g) = sum_c pi_c * mu_c(g)
Midpoint identity (exact):  d(pi*mu)_c = mubar_c*dpi_c + pibar_c*dmu_c
=> dE(g) = COMP(g) + INTR(g) exactly.
Projection fractions:  frac_comp = <dE,COMP>/<dE,dE> ,  frac_intr = <dE,INTR>/<dE,dE> ,  sum=1.
Done in linear CPM (mixture is linear in counts). Reported on expressed genes and,
separately, on the 2000 most-variable genes (robustness to housekeeping dominance).
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import SCATLAS, require
SP = str(require(SCATLAS))
obs=pd.read_parquet(SP+"/obs.parquet"); obs=obs[obs.disease!="normal"]
PB=np.load(SP+"/pb_counts.npy"); gm=pd.read_parquet(SP+"/pb_groupmeta.parquet")
donmeta=obs.drop_duplicates("donor_id").set_index("donor_id")
CT=list(pd.Categorical(obs["cell_type"]).categories)

# per-(donor,celltype) CPM  and cell counts
cpm=PB/ PB.sum(1,keepdims=True)*1e6
gm=gm.reset_index(drop=True)
# per-donor cell-type proportions (all donors >=100 cells)
donor_ct=obs.groupby(["donor_id","cell_type"],observed=True).size().unstack(fill_value=0).reindex(columns=CT,fill_value=0)
prop=donor_ct.div(donor_ct.sum(1),axis=0); prop=prop[donor_ct.sum(1)>=100]
alld=set(prop.index)
MINCELL=20
# index: for each (donor,celltype) the pseudobulk row
rowof={(r.donor,r.celltype):i for i,r in gm.iterrows()}

def group_profile(donors):
    """return pi_c (14,), mu_c (14 x genes) averaged over donors in group."""
    pi=prop.loc[list(donors),CT].mean(0).values
    mu=np.zeros((len(CT),PB.shape[1]))
    for j,ct in enumerate(CT):
        rows=[rowof[(d,ct)] for d in donors if (d,ct) in rowof and gm.loc[rowof[(d,ct)],"ncells"]>=MINCELL]
        if rows: mu[j]=cpm[rows].mean(0)
        else:    mu[j]=cpm[[rowof[(d,ct)] for d in gm.donor.unique() if (d,ct) in rowof]].mean(0) if any((d,ct) in rowof for d in gm.donor.unique()) else 0
    return pi,mu

def carriers(m,field):
    s=donmeta[field].astype(str)
    if field=="Mutations": return set(s[s.str.contains(rf"\b{m}\b",regex=True,na=False)].index)&alld
    return set(s[s.str.contains(m,regex=False,na=False)].index)&alld

drivers=[("RUNX1-RUNX1T1","Translocations"),("CBFB-MYH11","Translocations"),("MLL","Translocations"),
 ("NPM1","Mutations"),("FLT3-ITD","Mutations"),("FLT3-TKD","Mutations"),("KIT","Mutations"),
 ("NRAS","Mutations"),("KRAS","Mutations"),("PTPN11","Mutations"),("DNMT3A","Mutations"),
 ("TET2","Mutations"),("IDH1","Mutations"),("IDH2","Mutations"),("ASXL1","Mutations"),
 ("SRSF2","Mutations"),("RUNX1","Mutations"),("CEBPA","Mutations"),("WT1","Mutations"),("TP53","Mutations")]
label={"MLL":"KMT2A-r","RUNX1":"RUNX1(mut)"}

# gene sets
meanCPM=cpm.mean(0); expressed=meanCPM>1
hv=np.argsort(-cpm.var(0)); hvset=np.zeros(cpm.shape[1],bool); hvset[hv[:2000]]=True

def partition(pos,neg,mask):
    piP,muP=group_profile(pos); piN,muN=group_profile(neg)
    dpi=piP-piN; pib=(piP+piN)/2; dmu=muP-muN; mub=(muP+muN)/2
    COMP=mub.T@dpi              # genes,
    INTR=dmu.T@pib
    dE=(muP.T@piP)-(muN.T@piN)  # exact bulk diff
    m=mask
    denom=np.dot(dE[m],dE[m])
    fc=np.dot(dE[m],COMP[m])/denom; fi=np.dot(dE[m],INTR[m])/denom
    return fc,fi,np.linalg.norm(dE[m]),np.linalg.norm(COMP[m]),np.linalg.norm(INTR[m])

rows=[]
for m,field in drivers:
    pos=carriers(m,field); neg=alld-pos
    if len(pos)<5: continue
    fc,fi,nE,nC,nI=partition(pos,neg,expressed)
    fch,fih,_,_,_=partition(pos,neg,hvset)
    rows.append(dict(driver=label.get(m,m),n_pos=len(pos),
        dE_norm=round(nE,1),frac_comp=round(fc,2),frac_intr=round(fi,2),
        frac_comp_HVG=round(fch,2),frac_intr_HVG=round(fih,2)))
res=pd.DataFrame(rows).sort_values("frac_intr")
pd.set_option("display.width",200)
print("=== VARIANCE PARTITION per driver (mut+ vs mut- bulk change) ===")
print("frac_comp+frac_intr=1 exactly; dE_norm = total magnitude of expression change\n")
print(res.to_string(index=False))
res.to_csv(SP+"/variance_partition.csv",index=False)

# stacked bar (HVG version, less housekeeping-dominated)
r=res.sort_values("frac_intr_HVG")
fig,ax=plt.subplots(figsize=(9,8))
y=np.arange(len(r))
ax.barh(y,r["frac_comp_HVG"],color="#2c7fb8",label="compositional")
ax.barh(y,r["frac_intr_HVG"],left=r["frac_comp_HVG"],color="#d95f0e",label="cell-intrinsic")
ax.set_yticks(y); ax.set_yticklabels(r["driver"]+"  (n="+r["n_pos"].astype(str)+")")
ax.axvline(0.5,color="k",ls="--",lw=.8)
ax.set_xlabel("fraction of bulk expression change (HVG, top-2000 variable genes)")
ax.set_title("Composition vs cell-intrinsic partition per AML driver (scAtlas)")
ax.legend(loc="lower right"); ax.set_xlim(0,1)
plt.tight_layout(); plt.savefig(SP+"/variance_partition.png",dpi=130)
print("\nsaved variance_partition.csv + .png")
