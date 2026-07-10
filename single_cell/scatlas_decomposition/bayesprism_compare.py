"""BayesPrism bulk composition vs single-cell — same drivers x 14 cell types.
Tests whether proper Bayesian deconvolution agrees with single-cell better than NNLS."""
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

# BULK BayesPrism
Pb=pd.read_csv(OUT+"/bayesprism_theta.csv",index_col=0); Pb.columns=[short[c] for c in Pb.columns]
meta=pd.read_csv(AML+"/meta.csv").set_index("sample_id")
ab=pd.read_csv(AML+"/aberrations/aberrations_oh.csv",index_col=0)
bs=[x for x in Pb.index if x in meta.index]; Pb=Pb.loc[bs]
whoB=meta.reindex(bs)["WHO_2022"].astype(str)
fusmap={"RUNX1-RUNX1T1":"RUNX1-RUNX1T1","CBFB-MYH11":"CBFB-MYH11","KMT2A-r":"KMT2A","PML-RARA":"PML-RARA","NUP98":"NUP98"}
def bcar(name,kind):
    if kind=="fus": return set(np.array(bs)[(whoB==fusmap[name]).values])
    return set(ab.index[ab.get(name,pd.Series(0,index=ab.index)).astype(bool)]) & set(bs)

# SINGLE-CELL
obs=pd.read_parquet(SP+"/obs.parquet"); obs=obs[obs.disease!="normal"]
dc=obs.groupby(["donor_id","cell_type"],observed=True).size().unstack(fill_value=0).reindex(columns=CTfull,fill_value=0)
Ps=dc.div(dc.sum(1),axis=0); Ps=Ps[dc.sum(1)>=100]; Ps.columns=[short[c] for c in Ps.columns]
donm=obs.drop_duplicates("donor_id").set_index("donor_id")
fusSC={"RUNX1-RUNX1T1":"RUNX1-RUNX1T1","CBFB-MYH11":"CBFB-MYH11","KMT2A-r":"MLL","PML-RARA":"PML-RARA","NUP98":"NUP98"}
def scar(name,kind):
    if kind=="fus": return set(donm.index[donm["Translocations"].astype(str).str.contains(fusSC[name],na=False)])&set(Ps.index)
    return set(donm.index[donm["Mutations"].astype(str).str.contains(rf"\b{name}\b",regex=True,na=False)])&set(Ps.index)

drs=[d[0] for d in drivers]
Cb=pd.DataFrame(index=drs,columns=CTS,dtype=float); Pbp=Cb.copy(); Cs=Cb.copy(); Psp=Cb.copy(); keep=[]
for name,kind in drivers:
    pb=bcar(name,kind); nb=set(Pb.index)-pb
    if len(pb)<10: continue
    keep.append(name)
    for c in CTS: Cb.loc[name,c],Pbp.loc[name,c]=lfc_p(Pb,pb,nb)[c]
    ps=scar(name,kind); ns=set(Ps.index)-ps
    if len(ps)>=5:
        for c in CTS: Cs.loc[name,c],Psp.loc[name,c]=lfc_p(Ps,ps,ns)[c]
Cb,Cs,Pbp,Psp=Cb.loc[keep],Cs.loc[keep],Pbp.loc[keep],Psp.loc[keep]

both=Cs.notna()&Cb.notna(); x=Cb.values[both.values]; y=Cs.values[both.values]
ok=~np.isnan(x)&~np.isnan(y); r=np.corrcoef(x[ok],y[ok])[0,1]
# per-driver agreement
pdr=[]
for d in keep:
    xi=Cb.loc[d].values.astype(float); yi=Cs.loc[d].values.astype(float); m=~np.isnan(xi)&~np.isnan(yi)
    if m.sum()>=6 and np.std(xi[m])>0 and np.std(yi[m])>0: pdr.append((d,round(np.corrcoef(xi[m],yi[m])[0,1],2)))
print(f"BayesPrism bulk vs single-cell composition agreement: overall cell-level r={r:.2f} (NNLS was 0.23)")
print("per-driver cross-cell-type correlation (composition pattern match):")
for d,rr in sorted(pdr,key=lambda z:-z[1]): print(f"   {d:15s} r={rr:+.2f}")

fig,(a1,a2)=plt.subplots(1,2,figsize=(20,8.5),sharey=True)
for ax,M,Pv,ttl in [(a1,Cb,Pbp,"BULK — BayesPrism (n=%d)"%len(Pb)),(a2,Cs,Psp,"SINGLE-CELL (n=%d)"%len(Ps))]:
    im=ax.imshow(M.values.astype(float),cmap="RdBu_r",norm=TwoSlopeNorm(0,vmin=-2.5,vmax=2.5),aspect="auto")
    ax.set_xticks(range(len(CTS))); ax.set_xticklabels(CTS,rotation=55,ha="right")
    ax.set_yticks(range(len(keep))); ax.set_yticklabels(keep)
    for i in range(len(keep)):
        for j in range(len(CTS)):
            v=Pv.iloc[i,j]
            if pd.notna(v) and v<0.05: ax.text(j,i,"*",ha="center",va="center",fontsize=9,fontweight="bold")
    ax.axvline(6.5,color="k",ls="--",lw=1); ax.set_title(ttl)
    plt.colorbar(im,ax=ax,fraction=.04,pad=.02,label="enriched → ← depleted")
plt.suptitle(f"Which cell type each driver enriches — BayesPrism bulk vs single-cell (r={r:.2f})",fontsize=13,y=1.01)
plt.tight_layout(); plt.savefig(OUT+"/bayesprism_vs_sc_composition.png",dpi=130,bbox_inches="tight")
Cb.to_csv(OUT+"/bayesprism_composition_lfc.csv")
print("saved bayesprism_vs_sc_composition.png + bayesprism_composition_lfc.csv")
