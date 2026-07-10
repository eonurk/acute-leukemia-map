"""Export InstaPrism inputs with a MERGED reference: BoneMarrowMap + thymic early-T states.

BMM covers AML + B-ALL (myeloid, erythroid, HSPC, B-development) but lacks T-cell precursors.
We add thymic ETP/DN/DP/T-entry states (Park thymus, raw counts) so T-ALL maps to its true
early-thymocyte arrest instead of collapsing onto B/CLP.
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd, anndata as ad
import scipy.sparse as sp, scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
S = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm"
BMM = S + "/bmm.h5ad"
THYRAW = S + "/thymus.h5ad"                      # raw counts, all thymus cells
TCSV = S + "/HTA08.v01.A06.Science_human_tcells.csv"
SCAT = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/8dbabb0a-d0da-41f1-bbbf-5123254173f3/scratchpad/scatlas"
WD = os.environ.get("INSTAPRISM_WD", S + "/instaprism_merged")
os.makedirs(WD, exist_ok=True)
PER_STATE = 400
sys.path.insert(0, HERE)
from build_fine_reference import GROUPS
from bulk_matrix import load_expanded_symbol_counts

ETMAP = {"DN(early)": "ETP-T", "DN(P)": "DN-T", "DN(Q)": "DN-T",
         "DP(P)": "DP-T", "DP(Q)": "DP-T", "αβT(entry)": "T-entry"}

# BayesPrism-standard gene cleanup: ribosomal + mito dominate the likelihood; cell-cycle genes
# make proliferating blasts load onto proliferating normal states (Pre-B hematogones, cycling);
# sex/lncRNA add donor confounds. Removing them is mandatory preprocessing.
CC = set("""MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1 HELLS RFC2
RPA2 NASP RAD51AP1 GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2 RAD51 RRM2 CDC45 CDC6 EXO1 TIPIN
DSCC1 BLM CASP8AP2 USP1 CLSPN POLA1 CHAF1B BRIP1 E2F8 HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A
NDC80 CKS2 NUF2 CKS1B MKI67 TMPO CENPF TACC3 SMC4 CCNB2 CKAP2L CKAP2 AURKB BUB1 KIF11 ANP32E
TUBB4B GTSE1 KIF20B HJURP CDCA3 CDC20 TTK CDC25C KIF2C RANGAP1 NCAPD2 DLGAP5 CDCA2 CDCA8 ECT2
KIF23 HMMR AURKA PSRC1 ANLN LBR CKAP5 CENPE CTCF NEK2 G2E3 GAS2L3 CBX5 CENPA MLF1IP FAM64A HN1""".split())
SEX = {"XIST", "RPS4Y1", "DDX3Y", "UTY", "KDM5D", "USP9Y", "ZFY", "EIF1AY", "TXLNGY",
       "NLGN4Y", "PRKY", "TMSB4Y", "KDM5C", "TSIX"}
OTHER = {"MALAT1", "NEAT1"}


def clean(genes):
    out = []
    for g in genes:
        if g.startswith(("RPL", "RPS", "MRPL", "MRPS", "MT-", "RP11-", "RP4-", "LINC")):
            continue
        if g in CC or g in SEX or g in OTHER:
            continue
        out.append(g)
    return np.array(out)


def uniq_first(var):
    seen = {}; keep = []
    for i, g in enumerate(var):
        if g not in seen:
            seen[g] = i; keep.append(i)
    return np.array(keep), np.array([var[i] for i in keep])


def main():
    rng = np.random.default_rng(0)
    df = load_expanded_symbol_counts()
    bulk_syms = set(df.index)

    # BMM reference cells (raw counts), subsample per fine state
    A = ad.read_h5ad(BMM, backed="r")
    bvar = np.array([str(g) for g in A.var_names]); bkeep, bvar = uniq_first(bvar)
    fine = A.obs["CellType"].astype(str).values
    broad = np.array([GROUPS.get(c, c) for c in fine])
    ok = np.array([b is not None and b != "None" for b in broad])
    bidx = []
    for st in np.unique(fine[ok]):
        ii = np.where(ok & (fine == st))[0]
        bidx.extend(rng.choice(ii, min(PER_STATE, len(ii)), replace=False).tolist())
    bidx = np.array(sorted(bidx))

    # Thymus early-T cells (raw counts), subsample per grouped state
    T = ad.read_h5ad(THYRAW, backed="r")
    tvar = np.array([str(g) for g in T.var_names]); tkeep, tvar = uniq_first(tvar)
    csv = pd.read_csv(TCSV).set_index("index")["cell types"]
    tobs = np.array([str(b) for b in T.obs_names])
    tstate = np.array([ETMAP.get(csv.get(b, ""), "") for b in tobs])
    tidx = []
    for st in [s for s in set(ETMAP.values())]:
        ii = np.where(tstate == st)[0]
        if len(ii): tidx.extend(rng.choice(ii, min(PER_STATE, len(ii)), replace=False).tolist())
    tidx = np.array(sorted(tidx))

    # shared genes across all three, then BayesPrism gene cleanup
    shared = np.array(sorted(set(bvar) & set(tvar) & bulk_syms))
    shared = clean(shared)
    print(f"shared genes after cleanup: {len(shared)} | BMM cells {len(bidx)} | thymus early-T {len(tidx)}")
    bp = {g: i for i, g in enumerate(bvar)}; tp = {g: i for i, g in enumerate(tvar)}

    Xb = A[bidx].to_memory().X; Xb = Xb.tocsc() if sp.issparse(Xb) else sp.csc_matrix(Xb)
    Xb = Xb[:, bkeep][:, [bp[g] for g in shared]]
    Xt = T[tidx].to_memory().X; Xt = Xt.tocsc() if sp.issparse(Xt) else sp.csc_matrix(Xt)
    Xt = Xt[:, tkeep][:, [tp[g] for g in shared]]
    refX = sp.vstack([sp.csr_matrix(Xb), sp.csr_matrix(Xt)])

    state = np.concatenate([fine[bidx], tstate[tidx]])
    ctype = np.concatenate([broad[bidx], tstate[tidx]])       # T-precursors: state==type

    sio.mmwrite(os.path.join(WD, "ref_counts.mtx"), refX)
    open(os.path.join(WD, "ref_genes.txt"), "w").write("\n".join(shared))
    pd.DataFrame({"cell.state": state, "cell.type": ctype}).to_csv(WD + "/ref_labels.csv", index=False)

    B = df.loc[shared].to_numpy(dtype=float)
    sio.mmwrite(os.path.join(WD, "bulk_counts.mtx"), sp.csr_matrix(B))
    open(os.path.join(WD, "bulk_samples.txt"), "w").write("\n".join(map(str, df.columns)))
    print(f"wrote merged inputs: ref {refX.shape} (cells x genes), {len(set(ctype))} cell.types "
          f"(+ETP-T/DN-T/DP-T/T-entry) | bulk {B.shape}")


if __name__ == "__main__":
    main()
