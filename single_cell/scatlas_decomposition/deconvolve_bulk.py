"""Deconvolve AMLmap bulk into scAtlas cell-type proportions (NNLS), so bulk and
single-cell use the SAME cell types. Then redo the composition-vs-intrinsic partition
with composition = deconvolved proportions + scAtlas reference profiles, and compare
to the single-cell partition on this common definition."""
import numpy as np, pandas as pd
from scipy.optimize import nnls
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import RNASEQ, SCATLAS, require
AML = str(RNASEQ / "AML"); OUT = str(_pathlib.Path(__file__).resolve().parent)
SP = str(require(SCATLAS))
# ---- scAtlas reference: mean CPM per cell type (14) ----
PB=np.load(SP+"/pb_counts.npy"); gm=pd.read_parquet(SP+"/pb_groupmeta.parquet")
ens=np.load(SP+"/pb_ens.npy",allow_pickle=True)
ens=np.array([e.split(".")[0] for e in ens])
cpm=PB/PB.sum(1,keepdims=True)*1e6
CT=sorted(gm.celltype.unique())
ref=np.zeros((len(CT),PB.shape[1]))
for j,ct in enumerate(CT):
    rows=gm.index[(gm.celltype==ct)&(gm.ncells>=20)]
    ref[j]=cpm[rows].mean(0)
refdf=pd.DataFrame(ref.T,index=ens,columns=CT)
refdf=refdf[~refdf.index.duplicated()]

# ---- marker genes: top specific genes per cell type ----
logref=np.log2(refdf.values+1)
spec=logref-logref.mean(1,keepdims=True)      # specificity vs mean of other types
markers=set()
for j in range(len(CT)):
    top=refdf.index[np.argsort(-spec[:,j])[:60]]
    markers.update(top)
markers=sorted(markers)
print("cell types:",len(CT),"| marker genes:",len(markers))

# ---- bulk ----
cnt=pd.read_parquet(AML+"/../combined_final_counts.parquet").set_index("Gene")
cnt.index=[g.split(".")[0] for g in cnt.index]
meta=pd.read_csv(AML+"/meta.csv").set_index("sample_id")
samples=[s for s in cnt.columns if s in meta.index]
bulkcpm=cnt[samples]; bulkcpm=bulkcpm/bulkcpm.sum(0)*1e6
mk=[g for g in markers if g in bulkcpm.index and g in refdf.index]
print("markers usable in bulk:",len(mk))
Sig=refdf.loc[mk,CT].values                    # markers x celltypes
B=np.log2(bulkcpm.loc[mk,samples].values+1)     # markers x samples (log for scale balance)
Siglog=np.log2(Sig+1)
prop=np.zeros((len(samples),len(CT)))
for i in range(len(samples)):
    x,_=nnls(Siglog,B[:,i]); prop[i]=x/ (x.sum()+1e-9)
P=pd.DataFrame(prop,index=samples,columns=CT)
P.to_csv(OUT+"/bulk_deconv_proportions.csv")

# ---- SANITY: deconvolved monocyte vs FAB, blast% vs progenitor content ----
short={c:c.replace(" cell","").replace("hematopoietic stem","HSC").replace("common myeloid progenitor","CMP").replace("granulocyte monocyte progenitor","GMP").replace("megakaryocyte-erythroid progenitor","MEP") for c in CT}
fab=meta.loc[samples,"FAB"].astype(str)
mono=P["monocyte"]
print("\nSANITY — deconvolved monocyte fraction by FAB (expect M5>M4>M1/M2):")
print(mono.groupby(fab).median().reindex(["M0","M1","M2","M3","M4","M5","M6","M7"]).round(3).to_string())
# APL check
apl=meta.loc[samples,"WHO_2022"].astype(str)=="PML-RARA"
print(f"\nAPL(PML-RARA) GMP+promono fraction: {(P['granulocyte monocyte progenitor cell']+P['promonocyte'])[apl].median():.2f} vs other {(P['granulocyte monocyte progenitor cell']+P['promonocyte'])[~apl].median():.2f}")
blast=pd.to_numeric(meta.loc[samples,"blasts"],errors="coerce")
lymph=P[["T cell","B cell","natural killer cell"]].sum(1)
print(f"blast% vs deconvolved lymphoid fraction Pearson r: {np.corrcoef(blast.fillna(blast.mean()),lymph)[0,1]:.2f} (expect negative)")

# ---- PARTITION with common composition definition ----
allg=cnt.index[cnt.index.isin(refdf.index)]
allg=allg[~allg.duplicated()]
Ecpm=bulkcpm.loc[allg,samples]; Elin=Ecpm.values                 # genes x samples, linear CPM
Ref=refdf.loc[allg,CT].values                                     # genes x celltypes
Ehat=Ref@P.loc[samples,CT].values.T                               # genes x samples (composition-predicted)
Rres=Elin-Ehat
gvar=Elin.var(1); hv=np.argsort(-gvar)[:2000]; hvmask=np.zeros(len(allg),bool); hvmask[hv]=True
def carriers_ab(g):
    ab=pd.read_csv(AML+"/aberrations/aberrations_oh.csv",index_col=0)
    return ab.reindex(samples)[g].fillna(0).values.astype(bool) if g in ab.columns else None
ab=pd.read_csv(AML+"/aberrations/aberrations_oh.csv",index_col=0).reindex(samples).fillna(0)
who=meta.loc[samples,"WHO_2022"].astype(str).values
def frac(pos):
    dE=Elin[:,pos].mean(1)-Elin[:,~pos].mean(1)
    dH=Ehat[:,pos].mean(1)-Ehat[:,~pos].mean(1)
    m=hvmask; den=np.dot(dE[m],dE[m])
    return np.dot(dE[m],dH[m])/den
drv_mut=["NPM1","FLT3","DNMT3A","TET2","RUNX1","TP53","CEBPA","ASXL1","KIT","NRAS","KRAS","PTPN11","SRSF2","U2AF1","WT1"]
fus={"RUNX1-RUNX1T1":"RUNX1-RUNX1T1","CBFB-MYH11":"CBFB-MYH11","KMT2A-r":"KMT2A","PML-RARA":"PML-RARA","NUP98":"NUP98"}
rows=[]
for g in drv_mut:
    if g not in ab.columns: continue
    pos=ab[g].values.astype(bool)
    if pos.sum()<10: continue
    rows.append(dict(driver=g,n_pos=int(pos.sum()),frac_comp_deconv=round(frac(pos),2)))
for lab,cls in fus.items():
    pos=(who==cls)
    if pos.sum()<10: continue
    rows.append(dict(driver=lab,n_pos=int(pos.sum()),frac_comp_deconv=round(frac(pos),2)))
res=pd.DataFrame(rows)
res.to_csv(OUT+"/bulk_partition_deconv.csv",index=False)

# compare to single-cell + old score-based bulk
sc=pd.read_csv(OUT+"/variance_partition.csv")[["driver","frac_comp","n_pos"]].rename(columns={"frac_comp":"sc","n_pos":"sc_n"})
sco=pd.read_csv(OUT+"/bulk_variance_partition.csv")[["driver","frac_comp"]].rename(columns={"frac_comp":"bulk_scores"})
cmp=res.merge(sc,on="driver").merge(sco,on="driver")
print("\n=== bulk(deconv, same cell types) vs single-cell ===")
print(cmp.to_string(index=False))
for lab,col in [("deconv-bulk vs single-cell","frac_comp_deconv"),("score-bulk vs single-cell","bulk_scores")]:
    r=np.corrcoef(cmp[col],cmp["sc"])[0,1]; rw=np.corrcoef(cmp[cmp.sc_n>=13][col],cmp[cmp.sc_n>=13]["sc"])[0,1]
    print(f"{lab}: r_all={r:.2f}  r(sc_n>=13)={rw:.2f}")
print("\nsaved bulk_deconv_proportions.csv, bulk_partition_deconv.csv")
