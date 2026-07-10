"""Build (donor x cell_type) pseudobulk raw-count matrix from scAtlas raw/X by
chunked sparse matmul with a group indicator. Saves pseudobulk + group meta."""
import h5py, numpy as np, pandas as pd, scipy.sparse as sp
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import SCATLAS, require
SP = str(require(SCATLAS))
h=h5py.File(SP+"/aml_scatlas.h5ad","r")
obs=pd.read_parquet(SP+"/obs.parquet").reset_index(drop=True)
assert len(obs)==h["raw/X"].attrs["shape"][0]

# group = donor|celltype for AML cells only
aml=(obs.disease!="normal").values
grp_key=(obs.donor_id.astype(str)+"|"+obs.cell_type.astype(str)).where(aml,other="__skip__").values
groups=[g for g in pd.unique(grp_key) if g!="__skip__"]
gidx={g:i for i,g in enumerate(groups)}
cell_g=np.array([gidx.get(g,-1) for g in grp_key])
G=len(groups); N=len(obs); ncol=int(h["raw/X"].attrs["shape"][1])
print("cells",N,"groups",G,"genes",ncol)

data=h["raw/X"]["data"]; indices=h["raw/X"]["indices"]; indptr=h["raw/X"]["indptr"][:]
PB=np.zeros((G,ncol),dtype=np.float64)
CH=50000
for a in range(0,N,CH):
    b=min(a+CH,N)
    p0,p1=indptr[a],indptr[b]
    d=data[p0:p1]; idx=indices[p0:p1]; lip=indptr[a:b+1]-p0
    Xb=sp.csr_matrix((d,idx,lip),shape=(b-a,ncol))
    gl=cell_g[a:b]; keep=gl>=0
    rows=gl[keep]; cols=np.nonzero(keep)[0]
    Gb=sp.csr_matrix((np.ones(keep.sum()),(rows,cols)),shape=(G,b-a))
    PB+=(Gb@Xb).toarray()
    print(f"  chunk {a}-{b}",flush=True)

gm=pd.DataFrame({"group":groups})
gm[["donor","celltype"]]=gm["group"].str.split("|",expand=True)
gm["ncells"]=pd.Series(cell_g[cell_g>=0]).value_counts().reindex(range(G)).values
# gene symbols
sym=np.array([x.decode() if isinstance(x,bytes) else x for x in h["raw/var"]["gene_symbol"][:]])
ens=np.array([x.decode() if isinstance(x,bytes) else x for x in h["raw/var"]["ensembl_id"][:]])
np.save(SP+"/pb_counts.npy",PB)
gm.to_parquet(SP+"/pb_groupmeta.parquet")
np.save(SP+"/pb_symbols.npy",sym); np.save(SP+"/pb_ens.npy",ens)
print("saved pseudobulk:",PB.shape,"| nonempty groups:",(PB.sum(1)>0).sum())
