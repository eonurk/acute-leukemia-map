"""
scAtlas: compositional signature of each driver — which cell type does carrying
mutation/fusion X shift the sample toward? Uses only per-cell metadata (cell_type
proportions per donor), AML samples only. Univariate mut+ vs mut- (co-mutation
confound flagged separately).
"""
import numpy as np, pandas as pd
from scipy import stats
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import SCATLAS, require
SP = str(require(SCATLAS))
obs=pd.read_parquet(SP+"/obs.parquet")
obs=obs[obs.disease!="normal"].copy()

CT=list(obs['cell_type'].cat.categories)
# per-donor cell-type proportions
donor_ct=obs.groupby(["donor_id","cell_type"],observed=True).size().unstack(fill_value=0)
donor_ct=donor_ct.reindex(columns=CT,fill_value=0)
prop=donor_ct.div(donor_ct.sum(1),axis=0)
ncells=donor_ct.sum(1)
prop=prop[ncells>=100]                       # donors with >=100 cells
print("donors used:",len(prop))

# driver -> set of donors carrying it
donmeta=obs.drop_duplicates("donor_id").set_index("donor_id")
def carriers(driver,field):
    s=donmeta[field].astype(str)
    if field=="Mutations":
        return set(s[s.str.contains(rf"\b{driver}\b",regex=True,na=False)].index)
    else:
        return set(s[s.str.contains(driver,regex=False,na=False)].index)

drivers=[   # (label, matcher, field, class)
 ("NPM1","NPM1","Mutations","NPM1"),
 ("FLT3-ITD","FLT3-ITD","Mutations","Signaling"),
 ("FLT3-TKD","FLT3-TKD","Mutations","Signaling"),
 ("NRAS","NRAS","Mutations","Signaling"),("KRAS","KRAS","Mutations","Signaling"),
 ("KIT","KIT","Mutations","Signaling"),("PTPN11","PTPN11","Mutations","Signaling"),
 ("DNMT3A","DNMT3A","Mutations","Epigenetic"),("TET2","TET2","Mutations","Epigenetic"),
 ("IDH1","IDH1","Mutations","Epigenetic"),("IDH2","IDH2","Mutations","Epigenetic"),
 ("ASXL1","ASXL1","Mutations","Epigenetic"),
 ("SRSF2","SRSF2","Mutations","Splicing"),("U2AF1","U2AF1","Mutations","Splicing"),
 ("RUNX1(mut)","RUNX1","Mutations","TF"),("CEBPA","CEBPA","Mutations","TF"),
 ("WT1","WT1","Mutations","TF"),("GATA2","GATA2","Mutations","TF"),
 ("TP53","TP53","Mutations","TumorSuppr"),
 ("RUNX1-RUNX1T1","RUNX1-RUNX1T1","Translocations","Fusion_CBF"),
 ("CBFB-MYH11","CBFB-MYH11","Translocations","Fusion_CBF"),
 ("KMT2A-r","MLL","Translocations","Fusion_KMT2A"),
 ("PML-RARA","PML-RARA","Translocations","Fusion_APL"),
]

rows=[]; shift={}
alld=set(prop.index)
for lab,m,field,cls in drivers:
    pos=carriers(m,field)&alld; neg=alld-pos
    if len(pos)<5 or len(neg)<5:
        rows.append(dict(driver=lab,cls=cls,n_pos=len(pos),note="too few")); continue
    perct={}
    for ct in CT:
        a=prop.loc[list(pos),ct]; b=prop.loc[list(neg),ct]
        try: p=stats.mannwhitneyu(a,b,alternative="two-sided").pvalue
        except Exception: p=1.0
        lfc=np.log2((a.median()+0.01)/(b.median()+0.01))
        perct[ct]=(lfc,p,a.median(),b.median())
    shift[lab]=perct
    # composition magnitude = sum over cell types of |median prop diff|
    mag=sum(abs(perct[ct][2]-perct[ct][3]) for ct in CT)/2   # total variation distance
    # dominant enriched cell type
    enr=max(CT,key=lambda ct: perct[ct][0]); dep=min(CT,key=lambda ct: perct[ct][0])
    nsig=sum(perct[ct][1]<0.05 for ct in CT)
    rows.append(dict(driver=lab,cls=cls,n_pos=len(pos),comp_TVdist=round(mag,3),
        n_ct_sig=nsig,enriched_in=enr.replace(" cell",""),depleted_in=dep.replace(" cell",""),
        enr_lfc=round(perct[enr][0],2)))

res=pd.DataFrame(rows).sort_values("comp_TVdist",ascending=False)
pd.set_option("display.width",200,"display.max_colwidth",40)
print("\n=== COMPOSITIONAL signature per driver (AML donors, univariate) ===")
print(res.to_string(index=False))
res.to_csv(SP+"/driver_composition.csv",index=False)

# save the full per-celltype shift matrix (log2 fold-change of median proportion)
mat=pd.DataFrame({lab:{ct:shift[lab][ct][0] for ct in CT} for lab in shift}).T
mat.to_csv(SP+"/driver_ct_lfc.csv")
print("\nsaved driver_composition.csv + driver_ct_lfc.csv")
