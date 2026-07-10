"""Option A: BayesPrism reference WITH malignant cells (scAtlas).

Split by disease: malignant cells -> mal-<state>, normal cells -> norm-<state>. Bulk then
decomposes into malignant differentiation states (the leukemia's identity) + normal infiltrate,
instead of smearing blasts across normal states. Single dataset (no batch), Ensembl (matches bulk).
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd, anndata as ad
import scipy.sparse as sp, scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SCAT = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/8dbabb0a-d0da-41f1-bbbf-5123254173f3/scratchpad/scatlas"
WD = os.environ.get(
    "INSTAPRISM_WD",
    "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/instaprism_scatlas",
)
os.makedirs(WD, exist_ok=True)
PER_STATE, MINCELL = 350, 100
sys.path.insert(0, HERE)
from export_instaprism_merged import CC, SEX, OTHER

# curate the scAtlas fine states -> clean differentiation identities (None = drop junk/ambiguous)
SCGROUP = {
    "HSC": "HSC", "HSC-like": "HSC", "LSC": "LSC", "HSC_coarse": None, "Prog": None,
    "Prog-like": "Prog", "CMP": "CMP", "GMP": "GMP", "GMP-like": "GMP",
    "ProMono": "ProMono", "ProMono-like": "ProMono", "Mono": "Mono", "Mono-like": "Mono",
    "cDC": "DC", "cDC-like": "DC", "pDC": "pDC",
    "MEP": "MEP", "Ery": "Ery", "earlyEry": "Ery", "lateEry": "Ery",
    "B": "B", "ProB": "proB", "proB": "proB", "Plasma": "Plasma",
    "T": "T", "CTL": "T", "NK": "NK",
}


def main():
    A = ad.read_h5ad(SCAT + "/aml_scatlas.h5ad", backed="r")
    ens = np.array([g.split(".")[0] for g in A.var_names])
    symb = np.load(SCAT + "/pb_symbols.npy", allow_pickle=True).astype(str)
    of = pd.read_parquet(SCAT + "/obs_fine.parquet")
    assert len(of) == A.shape[0]
    # verify row alignment obs_fine <-> h5ad
    assert (of["disease"].astype(str).values[:2000] == A.obs["disease"].astype(str).values[:2000]).mean() > 0.98

    # scAtlas 'disease' is SAMPLE-level: lymphoid/plasma cells in AML samples are normal
    # bystanders mislabeled malignant. Keep only MYELOID malignant states (the leukemic clone);
    # all lymphoid signal -> normal states (correct: B-ALL blasts resemble normal pro-B).
    MAL_DROP = {"B", "proB", "T", "NK", "Plasma", "pDC"}
    fine = of["fine"].astype(str).values
    mal = of["disease"].astype(str).values != "normal"
    grp = np.array([SCGROUP.get(f) for f in fine], dtype=object)
    state = []
    for i in range(len(fine)):
        g = grp[i]
        if g is None or (mal[i] and g in MAL_DROP):
            state.append("__drop__")
        else:
            state.append(("mal-" if mal[i] else "norm-") + g)
    state = np.array(state)
    keep_state = {s for s in pd.unique(state) if s != "__drop__" and (state == s).sum() >= MINCELL}
    rng = np.random.default_rng(0)
    idx = []
    for s in sorted(keep_state):
        ii = np.where(state == s)[0]
        idx.extend(rng.choice(ii, min(PER_STATE, len(ii)), replace=False).tolist())
    idx = np.array(sorted(idx))
    print(f"reference cells {len(idx)} across {len(keep_state)} states "
          f"({sum('mal-' in s for s in keep_state)} malignant + {sum('norm-' in s for s in keep_state)} normal)")

    # bulk (Ensembl, raw counts)
    df = pd.read_csv(os.path.join(ROOT, "RNA-seq", "combined_with_ALL_counts.csv"), index_col=0)
    df.index = [g.split(".")[0] for g in df.index]; df = df[~df.index.duplicated()]

    # cleanup genes (map ensembl->symbol to drop ribo/mito/cell-cycle/sex)
    ens2sym = {}
    for e, s in zip(ens, symb):
        ens2sym.setdefault(e, s)
    def bad(e):
        s = ens2sym.get(e, "")
        return (s.startswith(("RPL", "RPS", "MRPL", "MRPS", "MT-")) or s in CC or s in SEX or s in OTHER)
    shared = np.array([g for g in sorted(set(ens) & set(df.index)) if not bad(g)])
    print(f"shared genes after cleanup: {len(shared)}")

    epos = {g: i for i, g in enumerate(ens)}
    X = A[idx].to_memory().X
    X = np.expm1(X.toarray() if sp.issparse(X) else np.asarray(X))     # log-norm -> linear
    X = X[:, [epos[g] for g in shared]]
    sio.mmwrite(os.path.join(WD, "ref_counts.mtx"), sp.csr_matrix(X))
    open(os.path.join(WD, "ref_genes.txt"), "w").write("\n".join(shared))
    pd.DataFrame({"cell.state": state[idx], "cell.type": state[idx]}).to_csv(WD + "/ref_labels.csv", index=False)

    B = df.loc[shared].to_numpy(dtype=float)
    sio.mmwrite(os.path.join(WD, "bulk_counts.mtx"), sp.csr_matrix(B))
    open(os.path.join(WD, "bulk_samples.txt"), "w").write("\n".join(map(str, df.columns)))
    print(f"wrote scAtlas inputs: ref {X.shape} | bulk {B.shape} | {len(keep_state)} states")


if __name__ == "__main__":
    main()
