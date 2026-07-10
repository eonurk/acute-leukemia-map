"""Rebuild pseudobulk keyed on a FINE hybrid cell label:
 fine = HSPC Cell Type where assigned (LSC/HSC-like/GMP-like/Prog-like...) else cell_type.
Splits the huge coarse 'HSC' blast bucket into the leukemic hierarchy."""
import h5py, numpy as np, pandas as pd, scipy.sparse as sp
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import SCATLAS, require
SP = str(require(SCATLAS))
h=h5py.File(SP+"/aml_scatlas.h5ad","r")
def cat(col):
    g=h["obs"][col]
    cats=np.array([c.decode() if isinstance(c,bytes) else c for c in g["categories"][:]])
    return pd.Categorical.from_codes(g["codes"][:],cats)
short={'hematopoietic stem cell':'HSC_coarse','common myeloid progenitor':'CMP',
 'granulocyte monocyte progenitor cell':'GMP','promonocyte':'ProMono','monocyte':'Mono',
 'conventional dendritic cell':'cDC','plasmacytoid dendritic cell':'pDC',
 'megakaryocyte-erythroid progenitor cell':'MEP','erythroid lineage cell':'Ery',
 'pro-B cell':'proB','B cell':'B','plasma cell':'Plasma','T cell':'T','natural killer cell':'NK'}
obs=pd.DataFrame({
 "donor_id":cat("donor_id").astype(str),
 "disease":cat("disease").astype(str),
 "ct":cat("cell_type").astype(str),
 "hspc":cat("HSPC Cell Type").astype(str),
 "Mutations":cat("Mutations").astype(str),
 "Translocations":cat("Translocations").astype(str)})
obs["fine"]=np.where(obs["hspc"].isin(["NA","nan",""]), obs["ct"].map(short), obs["hspc"])
obs.to_parquet(SP+"/obs_fine.parquet")
print("fine label counts:"); print(obs["fine"].value_counts().to_string())

aml=(obs.disease!="normal").values
grp_key=(obs.donor_id+"|"+obs.fine).where(aml,"__skip__").values
groups=[g for g in pd.unique(grp_key) if g!="__skip__"]
gidx={g:i for i,g in enumerate(groups)}; cell_g=np.array([gidx.get(g,-1) for g in grp_key])
G=len(groups); N=len(obs); ncol=int(h["raw/X"].attrs["shape"][1])
data=h["raw/X"]["data"]; indices=h["raw/X"]["indices"]; indptr=h["raw/X"]["indptr"][:]
PB=np.zeros((G,ncol)); CH=50000
for a in range(0,N,CH):
    b=min(a+CH,N); p0,p1=indptr[a],indptr[b]
    Xb=sp.csr_matrix((data[p0:p1],indices[p0:p1],indptr[a:b+1]-p0),shape=(b-a,ncol))
    gl=cell_g[a:b]; keep=gl>=0
    Gb=sp.csr_matrix((np.ones(keep.sum()),(gl[keep],np.nonzero(keep)[0])),shape=(G,b-a))
    PB+=(Gb@Xb).toarray()
gm=pd.DataFrame({"group":groups}); gm[["donor","fine"]]=gm["group"].str.split("|",expand=True)
gm["ncells"]=pd.Series(cell_g[cell_g>=0]).value_counts().reindex(range(G)).values
np.save(SP+"/pb_fine_counts.npy",PB); gm.to_parquet(SP+"/pb_fine_groupmeta.parquet")
print("\nsaved fine pseudobulk:",PB.shape,"groups")
