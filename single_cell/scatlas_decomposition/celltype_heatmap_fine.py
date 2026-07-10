"""Driver x FINE-cell-type decomposition (leukemic hierarchy resolution)."""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import SCATLAS, require
SP = str(require(SCATLAS))
obs=pd.read_parquet(SP+"/obs_fine.parquet")
# tidy labels: merge proB/ProB, HSC_coarse->HSC, drop tiny CTL
obs["fine"]=obs["fine"].replace({"proB":"ProB","HSC_coarse":"HSC","CTL":"NK"})
obs=obs[obs.disease!="normal"]
PB=np.load(SP+"/pb_fine_counts.npy"); gm=pd.read_parquet(SP+"/pb_fine_groupmeta.parquet")
gm["fine"]=gm["fine"].replace({"proB":"ProB","HSC_coarse":"HSC","CTL":"NK"})
sym=np.load(SP+"/pb_symbols.npy",allow_pickle=True)
donmeta=obs.drop_duplicates("donor_id").set_index("donor_id")

# order: blast/progenitor hierarchy -> mature myeloid -> erythroid -> lymphoid
ORDER=["HSC","HSC-like","LSC","Prog","Prog-like","CMP","GMP","GMP-like",
 "ProMono","ProMono-like","Mono-like","Mono","cDC-like","cDC","pDC",
 "MEP","earlyEry","lateEry","Ery","ProB","B","Plasma","T","NK"]
# malignant/myeloid hierarchy states for the intrinsic panel
MAL=["HSC","HSC-like","LSC","Prog","Prog-like","CMP","GMP","GMP-like",
 "ProMono","ProMono-like","Mono-like","Mono","cDC-like","MEP","earlyEry","lateEry","Ery"]

drivers=[("RUNX1-RUNX1T1","RUNX1-RUNX1T1","Translocations"),("CBFB-MYH11","CBFB-MYH11","Translocations"),
 ("KMT2A-r","MLL","Translocations"),
 ("FLT3-ITD","FLT3-ITD","Mutations"),("FLT3-TKD","FLT3-TKD","Mutations"),("KIT","KIT","Mutations"),
 ("NRAS","NRAS","Mutations"),("KRAS","KRAS","Mutations"),("PTPN11","PTPN11","Mutations"),
 ("DNMT3A","DNMT3A","Mutations"),("TET2","TET2","Mutations"),("IDH1","IDH1","Mutations"),
 ("IDH2","IDH2","Mutations"),("ASXL1","ASXL1","Mutations"),("SRSF2","SRSF2","Mutations"),
 ("NPM1","NPM1","Mutations"),("CEBPA","CEBPA","Mutations"),("RUNX1(mut)","RUNX1","Mutations"),
 ("WT1","WT1","Mutations"),("TP53","TP53","Mutations")]
def carriers(m,field):
    s=donmeta[field].astype(str)
    if field=="Mutations": return set(s[s.str.contains(rf"\b{m}\b",regex=True,na=False)].index)
    return set(s[s.str.contains(m,regex=False,na=False)].index)

donor_ct=obs.groupby(["donor_id","fine"]).size().unstack(fill_value=0).reindex(columns=ORDER,fill_value=0)
prop=donor_ct.div(donor_ct.sum(1),axis=0); prop=prop[donor_ct.sum(1)>=100]; alld=set(prop.index)
def logcpm(M): return np.log2(M/M.sum(1,keepdims=True)*1e6+1)

drs=[d[0] for d in drivers]
COMP=pd.DataFrame(index=drs,columns=ORDER,dtype=float); PSIG=COMP.copy()
INTR=pd.DataFrame(index=drs,columns=ORDER,dtype=float)
checkgenes={}
for lab,m,field in drivers:
    pos=carriers(m,field)&alld; neg=alld-pos
    for ct in ORDER:
        a=prop.loc[list(pos),ct]; b=prop.loc[list(neg),ct]
        COMP.loc[lab,ct]=np.log2((a.median()+.005)/(b.median()+.005))
        try: PSIG.loc[lab,ct]=stats.mannwhitneyu(a,b).pvalue
        except Exception: PSIG.loc[lab,ct]=1
    for ct in MAL:
        sub=gm[(gm.ncells>=20)&(gm.fine==ct)].copy(); sub["mut"]=sub["donor"].isin(pos)
        if sub["mut"].sum()<4 or (~sub["mut"]).sum()<4: continue
        L=logcpm(PB[sub.index.values]); expr=(L>1).mean(0)>0.5
        Lp,Ln=L[sub["mut"].values][:,expr],L[~sub["mut"].values][:,expr]
        _,p=stats.ttest_ind(Lp,Ln,axis=0,equal_var=False); p=np.nan_to_num(p,nan=1.0)
        op=np.argsort(p); r=p[op]*len(p)/(np.arange(len(p))+1); bh=np.minimum.accumulate(r[::-1])[::-1]
        fdr=np.empty_like(bh); fdr[op]=np.minimum(bh,1)
        INTR.loc[lab,ct]=int((fdr<0.1).sum())
        if (lab,ct) in [("KMT2A-r","GMP-like"),("KMT2A-r","LSC"),("KMT2A-r","GMP"),("NPM1","LSC"),("NPM1","GMP-like")]:
            eff=Lp.mean(0)-Ln.mean(0); gi=np.where(expr)[0]; o=np.argsort(fdr)[:10]
            checkgenes[(lab,ct)]=[(sym[gi[k]],round(float(eff[k]),1)) for k in o]

COMP.to_csv(SP+"/fine_composition_lfc.csv"); INTR.to_csv(SP+"/fine_intrinsic_nDE.csv")
print("KMT2A-r / NPM1 top intrinsic genes in leukemic-stem/GMP-like states:")
for k,v in checkgenes.items(): print(f"  {k}: {', '.join(f'{s}({fc:+.1f})' for s,fc in v)}")

fig,(a1,a2)=plt.subplots(1,2,figsize=(22,9),gridspec_kw={"width_ratios":[1,0.85]})
C=COMP.values.astype(float)
im1=a1.imshow(C,cmap="RdBu_r",norm=TwoSlopeNorm(0,vmin=-2.5,vmax=2.5),aspect="auto")
a1.set_xticks(range(len(ORDER))); a1.set_xticklabels(ORDER,rotation=55,ha="right",fontsize=8)
a1.set_yticks(range(len(drs))); a1.set_yticklabels(drs)
for i in range(len(drs)):
    for j in range(len(ORDER)):
        if PSIG.iloc[i,j]<0.05: a1.text(j,i,"*",ha="center",va="center",fontsize=9,fontweight="bold")
a1.set_title("A. COMPOSITION per fine state (log2FC prop, mut+ vs mut-; * p<0.05)")
plt.colorbar(im1,ax=a1,fraction=.03,pad=.02,label="enriched → ← depleted")
I=INTR.values.astype(float); Im=np.ma.masked_invalid(I)
im2=a2.imshow(Im,cmap="magma",aspect="auto")
a2.set_xticks(range(len(ORDER))); a2.set_xticklabels(ORDER,rotation=55,ha="right",fontsize=8)
a2.set_yticks(range(len(drs))); a2.set_yticklabels([])
for i in range(len(drs)):
    for j in range(len(ORDER)):
        if not np.ma.is_masked(Im[i,j]) and Im[i,j]>0:
            a2.text(j,i,int(Im[i,j]),ha="center",va="center",fontsize=6,
                    color="w" if Im[i,j]<np.nanmax(I)*0.6 else "k")
a2.set_title("B. CELL-INTRINSIC footprint per fine state (# DE genes FDR<0.1)")
plt.colorbar(im2,ax=a2,fraction=.03,pad=.02,label="# DE genes")
plt.suptitle("What each AML driver does — leukemic-hierarchy resolution (scAtlas)",fontsize=14,y=1.005)
plt.tight_layout(); plt.savefig(SP+"/driver_finecelltype_heatmap.png",dpi=130,bbox_inches="tight")
print("\nsaved driver_finecelltype_heatmap.png + fine_*.csv")
