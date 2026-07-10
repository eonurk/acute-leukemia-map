"""Recover fine resolution: relabel scAtlas cells at BoneMarrowMap-fine granularity by
marker-based projection (nearest BMM fine-state centroid), keeping mal-/norm- split.
Single dataset (scAtlas) so no batch; but now at BMM's 55-state resolution.
Writes InstaPrism inputs; then run_instaprism.R deconvolves.
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd, anndata as ad
import scipy.sparse as sp, scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
S = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm"
SCAT = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/8dbabb0a-d0da-41f1-bbbf-5123254173f3/scratchpad/scatlas"
WD = os.environ.get("INSTAPRISM_WD", S + "/instaprism_projected")
PER_STATE = 300
sys.path.insert(0, HERE)
from export_instaprism_merged import CC, SEX, OTHER
MAL_DROP = {"CD4 Naive", "CD4 Central Memory", "CD4 Effector Memory", "CD4 Regulatory",
            "CD8 Naive", "CD8 Central Memory", "CD8 Effector Memory 1", "CD8 Effector Memory 2",
            "CD8 Tissue Resident Memory", "T Proliferating", "NK", "NK CD56high", "NK Proliferating",
            "Mature B", "Immature B", "Small Pre-B", "Large Pre-B", "Pro-B VDJ", "Pro-B Cycling",
            "Pre-ProB", "Plasma Cell"}


def uniq_first(v):
    seen, keep = {}, []
    for i, g in enumerate(v):
        if g not in seen:
            seen[g] = i; keep.append(i)
    return np.array(keep), np.array([v[i] for i in keep])


def bmm_centroids():
    A = ad.read_h5ad(S + "/bmm.h5ad", backed="r")
    keep, var = uniq_first(np.array([str(g) for g in A.var_names]))
    ct = A.obs["CellType"].astype(str).values
    states = sorted(s for s in set(ct) if (ct == s).sum() >= 50)
    cen = np.zeros((len(states), len(var)))
    for j, s in enumerate(states):
        idx = np.where(ct == s)[0]
        acc = np.zeros(len(keep))
        for k in range(0, len(idx), 20000):
            X = A[idx[k:k + 20000]].to_memory().X
            X = X.toarray() if sp.issparse(X) else np.asarray(X)
            acc += np.asarray(X)[:, keep].sum(0)
        cen[j] = acc / (acc.sum() + 1e-9) * 1e4
    return cen, var, np.array(states)


def main():
    cen, bvar, bstates = bmm_centroids()
    print(f"BMM centroids: {cen.shape} ({len(bstates)} fine states)")
    logcen = np.log1p(cen)
    # marker genes: per state top specificity
    keepm = set()
    for j in range(len(bstates)):
        spec = logcen[j] - np.delete(logcen, j, 0).max(0)
        keepm.update(np.argsort(spec)[::-1][:120].tolist())
    markers = np.array(sorted(keepm))

    # scAtlas cells + ens->sym
    A = ad.read_h5ad(SCAT + "/aml_scatlas.h5ad", backed="r")
    ens = np.array([g.split(".")[0] for g in A.var_names])
    symb = np.load(SCAT + "/pb_symbols.npy", allow_pickle=True).astype(str)
    e2s = {}
    for e, s in zip(ens, symb):
        e2s.setdefault(e, s)
    scsym = np.array([e2s.get(g, "") for g in ens])
    of = pd.read_parquet(SCAT + "/obs_fine.parquet")
    mal = of["disease"].astype(str).values != "normal"
    scfine = of["fine"].astype(str).values
    rng = np.random.default_rng(0)
    idx = []
    for st in pd.unique(scfine):
        for d in [True, False]:
            ii = np.where((scfine == st) & (mal == d))[0]
            if len(ii) >= 50:
                idx.extend(rng.choice(ii, min(PER_STATE, len(ii)), replace=False).tolist())
    idx = np.array(sorted(idx))

    # project: correlate each scAtlas cell (marker genes) with BMM centroids
    bmark_sym = bvar[markers]
    smap = {s: i for i, s in enumerate(scsym)}
    common = [g for g in bmark_sym if g in smap and g != ""]
    cpos = [list(bvar).index(g) for g in common]; spos = [smap[g] for g in common]
    C = logcen[:, cpos]; C = (C - C.mean(1, keepdims=True))
    X = A[idx].to_memory().X
    X = np.asarray(X.todense()) if sp.issparse(X) else np.asarray(X)
    Q = X[:, spos]; Q = (Q - Q.mean(1, keepdims=True))
    corr = Q @ C.T / (np.linalg.norm(Q, axis=1, keepdims=True) * np.linalg.norm(C, axis=1)[None, :] + 1e-9)
    proj = bstates[np.argmax(corr, 1)]
    print("projected labels (top):", pd.Series(proj).value_counts().head(8).to_dict())

    malc = mal[idx]
    state = np.array(["__drop__" if (malc[i] and proj[i] in MAL_DROP)
                      else ("mal-" if malc[i] else "norm-") + proj[i] for i in range(len(idx))])
    keepcell = state != "__drop__"
    idx2, state = idx[keepcell], state[keepcell]
    good = {s for s in pd.unique(state) if (state == s).sum() >= 40}
    m2 = np.array([s in good for s in state]); idx2, state = idx2[m2], state[m2]
    print(f"reference cells {len(idx2)} across {len(set(state))} states")

    # bulk + shared cleaned genes (symbol space)
    df = pd.read_csv(os.path.join(ROOT, "RNA-seq", "combined_with_ALL_counts.csv"), index_col=0)
    df.index = [g.split(".")[0] for g in df.index]; df = df[df.index.isin(e2s)]
    df.index = [e2s[g] for g in df.index]; df = df[~df.index.duplicated()]
    def bad(s): return s.startswith(("RPL", "RPS", "MRPL", "MRPS", "MT-")) or s in CC or s in SEX or s in OTHER
    _, scsym_u = uniq_first(scsym)
    shared = np.array([g for g in sorted(set(scsym) & set(df.index)) if g and not bad(g)])
    print(f"shared genes: {len(shared)}")

    scpos = {}
    for i, g in enumerate(scsym):
        scpos.setdefault(g, i)
    Xr = A[idx2].to_memory().X
    Xr = np.expm1(np.asarray(Xr.todense()) if sp.issparse(Xr) else np.asarray(Xr))
    Xr = Xr[:, [scpos[g] for g in shared]]
    sio.mmwrite(os.path.join(WD, "ref_counts.mtx"), sp.csr_matrix(Xr))
    open(os.path.join(WD, "ref_genes.txt"), "w").write("\n".join(shared))
    pd.DataFrame({"cell.state": state, "cell.type": state}).to_csv(WD + "/ref_labels.csv", index=False)
    B = df.loc[shared].to_numpy(float)
    sio.mmwrite(os.path.join(WD, "bulk_counts.mtx"), sp.csr_matrix(B))
    open(os.path.join(WD, "bulk_samples.txt"), "w").write("\n".join(map(str, df.columns)))
    print(f"wrote projected inputs: ref {Xr.shape} | bulk {B.shape} | {len(set(state))} states")


if __name__ == "__main__":
    main()
