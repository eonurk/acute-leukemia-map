"""Driver x actual-cell-type view: what each mutation/fusion does to each cell type.
Panel A = COMPOSITIONAL enrichment (log2 fold-change of cell-type proportion, mut+ vs mut-).
Panel B = CELL-INTRINSIC footprint (# genes mut+!=mut- within that cell type, FDR<0.1)."""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import SCATLAS, require
SP = str(require(SCATLAS))
obs=pd.read_parquet(SP+"/obs.parquet"); obs=obs[obs.disease!="normal"]
PB=np.load(SP+"/pb_counts.npy"); gm=pd.read_parquet(SP+"/pb_groupmeta.parquet")
donmeta=obs.drop_duplicates("donor_id").set_index("donor_id")

# cell-type order along hematopoietic hierarchy + short labels
CTorder=['hematopoietic stem cell','common myeloid progenitor','granulocyte monocyte progenitor cell',
 'promonocyte','monocyte','conventional dendritic cell','plasmacytoid dendritic cell',
 'megakaryocyte-erythroid progenitor cell','erythroid lineage cell',
 'pro-B cell','B cell','plasma cell','T cell','natural killer cell']
short={'hematopoietic stem cell':'HSC','common myeloid progenitor':'CMP',
 'granulocyte monocyte progenitor cell':'GMP','promonocyte':'ProMono','monocyte':'Mono',
 'conventional dendritic cell':'cDC','plasmacytoid dendritic cell':'pDC',
 'megakaryocyte-erythroid progenitor cell':'MEP','erythroid lineage cell':'Ery',
 'pro-B cell':'proB','B cell':'B','plasma cell':'Plasma','T cell':'T','natural killer cell':'NK'}
MYELOID={'hematopoietic stem cell','common myeloid progenitor','granulocyte monocyte progenitor cell',
 'promonocyte','monocyte','megakaryocyte-erythroid progenitor cell','erythroid lineage cell'}

drivers=[("RUNX1-RUNX1T1","RUNX1-RUNX1T1","Translocations"),("CBFB-MYH11","CBFB-MYH11","Translocations"),
 ("KMT2A-r","MLL","Translocations"),
 ("FLT3-ITD","FLT3-ITD","Mutations"),("FLT3-TKD","FLT3-TKD","Mutations"),("KIT","KIT","Mutations"),
 ("NRAS","NRAS","Mutations"),("KRAS","KRAS","Mutations"),("PTPN11","PTPN11","Mutations"),
 ("DNMT3A","DNMT3A","Mutations"),("TET2","TET2","Mutations"),("IDH1","IDH1","Mutations"),
 ("IDH2","IDH2","Mutations"),("ASXL1","ASXL1","Mutations"),
 ("SRSF2","SRSF2","Mutations"),
 ("NPM1","NPM1","Mutations"),("CEBPA","CEBPA","Mutations"),("RUNX1(mut)","RUNX1","Mutations"),
 ("WT1","WT1","Mutations"),("TP53","TP53","Mutations")]

def carriers(m,field):
    s=donmeta[field].astype(str)
    if field=="Mutations": return set(s[s.str.contains(rf"\b{m}\b",regex=True,na=False)].index)
    return set(s[s.str.contains(m,regex=False,na=False)].index)

# per-donor cell-type proportions
donor_ct=obs.groupby(["donor_id","cell_type"],observed=True).size().unstack(fill_value=0).reindex(columns=CTorder,fill_value=0)
prop=donor_ct.div(donor_ct.sum(1),axis=0); prop=prop[donor_ct.sum(1)>=100]
alld=set(prop.index)

def logcpm(M): return np.log2(M/M.sum(1,keepdims=True)*1e6+1)

COMP=pd.DataFrame(index=[d[0] for d in drivers],columns=[short[c] for c in CTorder],dtype=float)
PSIG=COMP.copy(); INTR=COMP.copy()
for lab,m,field in drivers:
    pos=carriers(m,field)&alld; neg=alld-pos
    for ct in CTorder:
        a=prop.loc[list(pos),ct]; b=prop.loc[list(neg),ct]
        COMP.loc[lab,short[ct]]=np.log2((a.median()+.005)/(b.median()+.005))
        try: PSIG.loc[lab,short[ct]]=stats.mannwhitneyu(a,b).pvalue
        except Exception: PSIG.loc[lab,short[ct]]=1
    # intrinsic per cell type (myeloid only; lymphoid = bystander/confounded)
    for ct in CTorder:
        if ct not in MYELOID: continue
        sub=gm[(gm.ncells>=20)&(gm.celltype==ct)].copy(); sub["mut"]=sub["donor"].isin(pos)
        if sub["mut"].sum()<4 or (~sub["mut"]).sum()<4: continue
        L=logcpm(PB[sub.index.values]); expr=(L>1).mean(0)>0.5
        Lp,Ln=L[sub["mut"].values][:,expr],L[~sub["mut"].values][:,expr]
        _,p=stats.ttest_ind(Lp,Ln,axis=0,equal_var=False); p=np.nan_to_num(p,nan=1.0)
        op=np.argsort(p); r=p[op]*len(p)/(np.arange(len(p))+1); bh=np.minimum.accumulate(r[::-1])[::-1]
        fdr=np.empty_like(bh); fdr[op]=np.minimum(bh,1)
        INTR.loc[lab,short[ct]]=int((fdr<0.1).sum())

COMP.to_csv(SP+"/heatmap_composition_lfc.csv"); INTR.to_csv(SP+"/heatmap_intrinsic_nDE.csv")

# ---- plot: two aligned heatmaps ----
fig,(a1,a2)=plt.subplots(1,2,figsize=(19,9),gridspec_kw={"width_ratios":[1.05,0.75]})
cts=[short[c] for c in CTorder]; drs=[d[0] for d in drivers]
C=COMP.values.astype(float)
im1=a1.imshow(C,cmap="RdBu_r",norm=TwoSlopeNorm(0,vmin=-2.5,vmax=2.5),aspect="auto")
a1.set_xticks(range(len(cts))); a1.set_xticklabels(cts,rotation=45,ha="right")
a1.set_yticks(range(len(drs))); a1.set_yticklabels(drs)
for i in range(len(drs)):
    for j in range(len(cts)):
        if PSIG.iloc[i,j]<0.05: a1.text(j,i,"*",ha="center",va="center",fontsize=11,fontweight="bold")
a1.axvline(6.5,color="k",lw=1.2,ls="--")   # myeloid | lymphoid divider
a1.set_title("A. COMPOSITIONAL shift per cell type\n(log2 FC of cell-type proportion, mut+ vs mut-; * MW p<0.05)")
plt.colorbar(im1,ax=a1,fraction=.03,pad=.02,label="enriched →  (log2FC)  ← depleted")

I=INTR.values.astype(float); Im=np.ma.masked_invalid(I)
im2=a2.imshow(Im,cmap="magma",aspect="auto")
a2.set_xticks(range(len(cts))); a2.set_xticklabels(cts,rotation=45,ha="right")
a2.set_yticks(range(len(drs))); a2.set_yticklabels([])
for i in range(len(drs)):
    for j in range(len(cts)):
        if not np.ma.is_masked(Im[i,j]) and Im[i,j]>0:
            a2.text(j,i,int(Im[i,j]),ha="center",va="center",fontsize=6.5,
                    color="w" if Im[i,j]<Im.max()*0.6 else "k")
a2.set_title("B. CELL-INTRINSIC footprint per cell type\n(# genes mut+≠mut- within type, FDR<0.1; myeloid only)")
plt.colorbar(im2,ax=a2,fraction=.03,pad=.02,label="# DE genes")
plt.suptitle("What each AML driver does to each cell type (scAtlas, 153 AML donors)",fontsize=14,y=1.005)
plt.tight_layout(); plt.savefig(SP+"/driver_celltype_heatmap.png",dpi=130,bbox_inches="tight")
print("saved driver_celltype_heatmap.png + heatmap_*.csv")
print("\nComposition log2FC (rounded):"); print(COMP.round(1).to_string())
