"""Composition heatmap for BULK (deconvolved proportions) side-by-side with SINGLE-CELL,
same drivers x same 14 cell types. Shows whether each driver shifts the SAME cell types."""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import RNASEQ, SCATLAS, require
AML = str(RNASEQ / "AML"); OUT = str(_pathlib.Path(__file__).resolve().parent)
SP = str(require(SCATLAS))
CTfull=['hematopoietic stem cell','common myeloid progenitor','granulocyte monocyte progenitor cell',
 'promonocyte','monocyte','conventional dendritic cell','plasmacytoid dendritic cell',
 'megakaryocyte-erythroid progenitor cell','erythroid lineage cell','pro-B cell','B cell',
 'plasma cell','T cell','natural killer cell']
short={'hematopoietic stem cell':'HSC','common myeloid progenitor':'CMP','granulocyte monocyte progenitor cell':'GMP',
 'promonocyte':'ProMono','monocyte':'Mono','conventional dendritic cell':'cDC','plasmacytoid dendritic cell':'pDC',
 'megakaryocyte-erythroid progenitor cell':'MEP','erythroid lineage cell':'Ery','pro-B cell':'proB','B cell':'B',
 'plasma cell':'Plasma','T cell':'T','natural killer cell':'NK'}
CTS=[short[c] for c in CTfull]

drivers=[("RUNX1-RUNX1T1","fus"),("CBFB-MYH11","fus"),("KMT2A-r","fus"),("PML-RARA","fus"),("NUP98","fus"),
 ("NPM1","mut"),("FLT3","mut"),("KIT","mut"),("NRAS","mut"),("KRAS","mut"),("PTPN11","mut"),
 ("DNMT3A","mut"),("TET2","mut"),("ASXL1","mut"),("SRSF2","mut"),("U2AF1","mut"),
 ("RUNX1","mut"),("CEBPA","mut"),("WT1","mut"),("TP53","mut")]

def lfc_p(prop,pos,neg):
    out={}
    for c in prop.columns:
        a=prop.loc[list(pos),c]; b=prop.loc[list(neg),c]
        try: p=stats.mannwhitneyu(a,b).pvalue
        except Exception: p=1
        out[c]=(np.log2((a.median()+.005)/(b.median()+.005)),p)
    return out

# ---- BULK ----
Pb=pd.read_csv(OUT+"/bulk_deconv_proportions.csv",index_col=0); Pb.columns=[short[c] for c in Pb.columns]
meta=pd.read_csv(AML+"/meta.csv").set_index("sample_id")
ab=pd.read_csv(AML+"/aberrations/aberrations_oh.csv",index_col=0)
bs=Pb.index; whoB=meta.reindex(bs)["WHO_2022"].astype(str)
fusmap={"RUNX1-RUNX1T1":"RUNX1-RUNX1T1","CBFB-MYH11":"CBFB-MYH11","KMT2A-r":"KMT2A","PML-RARA":"PML-RARA","NUP98":"NUP98"}
def bulk_carriers(name,kind):
    if kind=="fus": return set(bs[whoB==fusmap[name]])
    return set(ab.index[ab.get(name,pd.Series(0,index=ab.index)).astype(bool)]) & set(bs)

# ---- SINGLE-CELL ----
obs=pd.read_parquet(SP+"/obs.parquet"); obs=obs[obs.disease!="normal"]
dc=obs.groupby(["donor_id","cell_type"],observed=True).size().unstack(fill_value=0).reindex(columns=CTfull,fill_value=0)
Ps=dc.div(dc.sum(1),axis=0); Ps=Ps[dc.sum(1)>=100]; Ps.columns=[short[c] for c in Ps.columns]
donm=obs.drop_duplicates("donor_id").set_index("donor_id")
fusSC={"RUNX1-RUNX1T1":"RUNX1-RUNX1T1","CBFB-MYH11":"CBFB-MYH11","KMT2A-r":"MLL","PML-RARA":"PML-RARA","NUP98":"NUP98"}
def sc_carriers(name,kind):
    if kind=="fus":
        return set(donm.index[donm["Translocations"].astype(str).str.contains(fusSC[name],na=False)]) & set(Ps.index)
    return set(donm.index[donm["Mutations"].astype(str).str.contains(rf"\b{name}\b",regex=True,na=False)]) & set(Ps.index)

drs=[d[0] for d in drivers]
Cb=pd.DataFrame(index=drs,columns=CTS,dtype=float); Pbp=Cb.copy()
Cs=pd.DataFrame(index=drs,columns=CTS,dtype=float); Psp=Cs.copy()
keep=[]
for name,kind in drivers:
    pb=bulk_carriers(name,kind); nb=set(Pb.index)-pb
    ps=sc_carriers(name,kind);  ns=set(Ps.index)-ps
    if len(pb)<10: continue
    keep.append(name)
    for c in CTS:
        l,p=lfc_p(Pb,pb,nb)[c]; Cb.loc[name,c]=l; Pbp.loc[name,c]=p
    if len(ps)>=5:
        for c in CTS:
            l,p=lfc_p(Ps,ps,ns)[c]; Cs.loc[name,c]=l; Psp.loc[name,c]=p
Cb=Cb.loc[keep]; Cs=Cs.loc[keep]; Pbp=Pbp.loc[keep]; Psp=Psp.loc[keep]
Cb.to_csv(OUT+"/bulk_composition_heatmap_lfc.csv")

# agreement: correlation of the two log2FC matrices over cells where both defined
both=Cs.notna()&Cb.notna()
x=Cb.values[both.values]; y=Cs.values[both.values]
r=np.corrcoef(x[~np.isnan(x)&~np.isnan(y)],y[~np.isnan(x)&~np.isnan(y)])[0,1]
print(f"cell-level composition log2FC agreement (bulk vs single-cell): Pearson r={r:.2f} over {(~np.isnan(x)&~np.isnan(y)).sum()} driver×celltype cells")

fig,(a1,a2)=plt.subplots(1,2,figsize=(20,8.5),sharey=True)
for ax,M,Pv,ttl in [(a1,Cb,Pbp,"BULK (deconvolved proportions, n=%d)"%len(Pb)),
                    (a2,Cs,Psp,"SINGLE-CELL (measured proportions, n=%d)"%len(Ps))]:
    im=ax.imshow(M.values.astype(float),cmap="RdBu_r",norm=TwoSlopeNorm(0,vmin=-2.5,vmax=2.5),aspect="auto")
    ax.set_xticks(range(len(CTS))); ax.set_xticklabels(CTS,rotation=55,ha="right")
    ax.set_yticks(range(len(keep))); ax.set_yticklabels(keep)
    for i in range(len(keep)):
        for j in range(len(CTS)):
            v=Pv.iloc[i,j]
            if pd.notna(v) and v<0.05: ax.text(j,i,"*",ha="center",va="center",fontsize=9,fontweight="bold")
    ax.axvline(6.5,color="k",ls="--",lw=1); ax.set_title(ttl)
    plt.colorbar(im,ax=ax,fraction=.04,pad=.02,label="enriched → ← depleted (log2FC)")
plt.suptitle(f"Which cell type each AML driver enriches — BULK vs SINGLE-CELL  (cell-level agreement r={r:.2f})",fontsize=13,y=1.01)
plt.tight_layout(); plt.savefig(OUT+"/bulk_vs_sc_composition_heatmap.png",dpi=130,bbox_inches="tight")
print("saved bulk_vs_sc_composition_heatmap.png + bulk_composition_heatmap_lfc.csv")
