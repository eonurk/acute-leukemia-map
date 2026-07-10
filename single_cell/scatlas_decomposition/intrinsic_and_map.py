"""Intrinsic footprint per driver: within-cell-type mut+ vs mut- pseudobulk DE.
Then combine with compositional axis -> the composition<->intrinsic map, and a
per-driver 'what it leads to' table (cell-type shift + top intrinsic genes)."""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import SCATLAS, require
SP = str(require(SCATLAS))
PB=np.load(SP+"/pb_counts.npy"); gm=pd.read_parquet(SP+"/pb_groupmeta.parquet")
sym=np.load(SP+"/pb_symbols.npy",allow_pickle=True)
obs=pd.read_parquet(SP+"/obs.parquet"); obs=obs[obs.disease!="normal"]
donmeta=obs.drop_duplicates("donor_id").set_index("donor_id")
comp=pd.read_csv(SP+"/driver_composition.csv")

def carriers(m,field):
    s=donmeta[field].astype(str)
    if field=="Mutations": return set(s[s.str.contains(rf"\b{m}\b",regex=True,na=False)].index)
    return set(s[s.str.contains(m,regex=False,na=False)].index)

drivers=[("NPM1","NPM1","Mutations"),("FLT3-ITD","FLT3-ITD","Mutations"),
 ("FLT3-TKD","FLT3-TKD","Mutations"),("NRAS","NRAS","Mutations"),("KRAS","KRAS","Mutations"),
 ("KIT","KIT","Mutations"),("PTPN11","PTPN11","Mutations"),
 ("DNMT3A","DNMT3A","Mutations"),("TET2","TET2","Mutations"),("IDH1","IDH1","Mutations"),
 ("IDH2","IDH2","Mutations"),("ASXL1","ASXL1","Mutations"),
 ("SRSF2","SRSF2","Mutations"),("RUNX1(mut)","RUNX1","Mutations"),("CEBPA","CEBPA","Mutations"),
 ("WT1","WT1","Mutations"),("TP53","TP53","Mutations"),
 ("RUNX1-RUNX1T1","RUNX1-RUNX1T1","Translocations"),("CBFB-MYH11","CBFB-MYH11","Translocations"),
 ("KMT2A-r","MLL","Translocations")]

def logcpm(M): return np.log2(M/ M.sum(1,keepdims=True)*1e6 + 1)

# restrict intrinsic test to myeloid/malignant compartments (lymphoid 'best CT'
# hits are bystander/batch confound, not the driver's cell-intrinsic program)
MYELOID={'hematopoietic stem cell','common myeloid progenitor',
 'megakaryocyte-erythroid progenitor cell','granulocyte monocyte progenitor cell',
 'promonocyte','monocyte','erythroid lineage cell'}
MINCELL=20; MINSIDE=4
rows=[]; topgenes={}
for lab,m,field in drivers:
    pos=carriers(m,field)
    best=None
    perct_hits=[]
    for ct,sub in gm[(gm.ncells>=MINCELL)&(gm.celltype.isin(MYELOID))].groupby("celltype"):
        d=sub.copy(); d["mut"]=d["donor"].isin(pos)
        if d["mut"].sum()<MINSIDE or (~d["mut"]).sum()<MINSIDE: continue
        M=PB[d.index.values]; L=logcpm(M)
        expr=(L>1).mean(0)>0.5
        Lp,Ln=L[d["mut"].values][:,expr], L[~d["mut"].values][:,expr]
        t,p=stats.ttest_ind(Lp,Ln,axis=0,equal_var=False)
        p=np.nan_to_num(p,nan=1.0)
        op=np.argsort(p); ranked=p[op]*len(p)/(np.arange(len(p))+1)
        bh=np.minimum.accumulate(ranked[::-1])[::-1]; fdr=np.empty_like(bh); fdr[op]=np.minimum(bh,1)
        eff=Lp.mean(0)-Ln.mean(0)
        nfdr=int((fdr<0.1).sum())
        perct_hits.append((ct,nfdr,int(d["mut"].sum()),int((~d["mut"]).sum())))
        if best is None or nfdr>best[1]:
            gi=np.where(expr)[0]; order=np.argsort(fdr)[:12]
            best=(ct,nfdr,[(sym[gi[o]],round(float(eff[o]),2),float(fdr[o])) for o in order])
    if best is None:
        rows.append(dict(driver=lab,intrinsic_bestCT="-",intrinsic_nDE=0,tested="no CT power")); continue
    total_de=sum(h[1] for h in perct_hits)
    rows.append(dict(driver=lab,intrinsic_bestCT=best[0].replace(" cell",""),intrinsic_nDE=best[1],
                     intrinsic_totalDE=total_de,n_CT_tested=len(perct_hits)))
    topgenes[lab]=best[2]

intr=pd.DataFrame(rows)
final=comp.merge(intr,on="driver",how="left")
final=final[final["note"].isna() if "note" in final else slice(None)]
keep=["driver","cls","n_pos","comp_TVdist","enriched_in","depleted_in","intrinsic_bestCT","intrinsic_nDE","intrinsic_totalDE"]
final=final[[c for c in keep if c in final]].sort_values("comp_TVdist",ascending=False)
pd.set_option("display.width",220,"display.max_colwidth",34)
print("=== DRIVER DECOMPOSITION: composition vs intrinsic ===")
print(final.to_string(index=False))
final.to_csv(SP+"/driver_decomposition.csv",index=False)

print("\n=== What each driver leads to (top intrinsic genes in most-affected cell type) ===")
for lab in final["driver"]:
    if lab in topgenes:
        g=", ".join(f"{s}({fc:+.1f})" for s,fc,q in topgenes[lab][:6] if q<0.25)
        print(f"  {lab:15s} [{final.set_index('driver').loc[lab,'intrinsic_bestCT']}] {g if g else '(no gene FDR<0.25)'}")

# ---- MAP: composition (x) vs intrinsic (y) ----
fig,ax=plt.subplots(figsize=(11,7.5))
cmap={"Signaling":"#e74c3c","Epigenetic":"#3498db","Splicing":"#9b59b6","TF":"#16a085",
      "NPM1":"#f39c12","TumorSuppr":"#7f8c8d","Fusion_CBF":"#2c3e50","Fusion_KMT2A":"#d35400","Fusion_APL":"#c0392b"}
d=final.dropna(subset=["comp_TVdist"])
for _,r in d.iterrows():
    c=cmap.get(r["cls"],"#333")
    ax.scatter(r["comp_TVdist"],r["intrinsic_nDE"],s=60+ (r["n_pos"]*6),c=c,alpha=.8,edgecolor="k",lw=.5)
    ax.annotate(r["driver"],(r["comp_TVdist"],r["intrinsic_nDE"]),fontsize=8,xytext=(4,3),textcoords="offset points")
ax.set_xlabel("COMPOSITIONAL shift (total-variation distance of cell-type mix)")
ax.set_ylabel("CELL-INTRINSIC footprint (# genes mut+≠mut- within best cell type, FDR<0.1)")
ax.set_title("AML drivers on the composition <-> intrinsic spectrum (scAtlas, 153 AML donors)")
handles=[plt.Line2D([],[],marker='o',ls='',color=c,label=k) for k,c in cmap.items()]
ax.legend(handles=handles,fontsize=8,title="class",loc="upper right")
plt.tight_layout(); plt.savefig(SP+"/driver_map.png",dpi=130)
print("\nsaved driver_decomposition.csv + driver_map.png")
