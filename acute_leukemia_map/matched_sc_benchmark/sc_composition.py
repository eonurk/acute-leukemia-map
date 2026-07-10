"""Single-cell composition 'truth' for the matched Leucegene specimens (GSE241989).

For each specimen we type EVERY single cell against the SAME 35-state reference
(reference_cordes_fine.npz by default) and the SAME specificity markers used for the bulk in
acute_leukemia_map/deconvolve.py, then take the per-specimen census (fraction of cells
per state). That census is the ground truth the bulk deconvolution methods are scored
against in benchmark_matched.py.

Why one reference for both sides: it removes the reference as a confounder, so the
benchmark isolates the real question -- does inverting the bulk mixture recover what you
see cell by cell? A malignant blast is typed to its nearest NORMAL state exactly as the
bulk NNLS projects it, so truth and prediction live in the same normal-state coordinates.
The sc census is therefore a per-cell PROJECTION, not an immunophenotype; the benchmark
measures self-consistency between bulk mixture-inversion and single-cell projection.

Reads   scrna/<specimen>/{matrix,features,barcodes}.tsv|mtx.gz   (10x, from GSE241989)
Writes  sc_composition.csv   specimen x 35 states  (cell-fraction census -- primary truth)
        sc_cell_assignments.csv.gz  per-cell projected state + score
        sc_qc.csv            per-specimen QC (n_barcodes, n_cells, median genes/UMIs, %mito)
"""
from __future__ import annotations
import os, sys, glob, gzip, time
import numpy as np, pandas as pd
from scipy.io import mmread

HERE = os.path.dirname(os.path.abspath(__file__))
MAP = os.path.dirname(HERE)                      # acute_leukemia_map/
ROOT = os.path.dirname(MAP)
sys.path.insert(0, os.path.join(ROOT, "src"))
import annotations as A                          # noqa: E402

SCRNA = os.path.join(HERE, "scrna")
REFERENCE = os.environ.get("REFERENCE_NPZ", os.path.join(MAP, "reference_cordes_fine.npz"))
PER_TYPE = 200                                   # identical to deconvolve.py marker rule
MIN_GENES, MIN_COUNTS, MAX_MITO = 200, 500, 0.20
MAXCELLS = int(os.environ.get("SC_MAXCELLS", "0"))   # 0 = use all QC cells


def read_features_symbols(path):
    """Return the features column that best matches reference gene SYMBOLS."""
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        rows = [ln.rstrip("\n").split("\t") for ln in fh]
    cols = list(zip(*rows))
    return [np.array(c, dtype=object) for c in cols]


def read_lines(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return [ln.rstrip("\n") for ln in fh]


def build_markers(sig, rgenes, cts, sc_genes):
    """Per-cell-type specificity markers over genes shared with the sc panel (as deconvolve.py)."""
    shared = np.array(sorted(set(sc_genes) & set(rgenes)))
    rpos = {g: i for i, g in enumerate(rgenes)}
    Rs = sig[[rpos[g] for g in shared]]                       # shared x states (linear)
    logR = np.log1p(Rs)
    keep = set()
    for j in range(len(cts)):
        spec = logR[:, j] - np.delete(logR, j, axis=1).max(1)
        keep.update(np.argsort(spec)[::-1][:PER_TYPE].tolist())
    markers = shared[sorted(keep)]
    mpos = {g: i for i, g in enumerate(shared)}
    Rm = np.log1p(Rs[[mpos[g] for g in markers]])             # markers x states (log)
    Rm = Rm - Rm.mean(0, keepdims=True)                       # center per state for Pearson
    Rm = Rm / (np.linalg.norm(Rm, axis=0, keepdims=True) + 1e-9)
    return markers, Rm


def type_cells(M, sc_symbols, markers, Rm):
    """Pearson-correlate each cell's log1p CP10k marker vector to each state; return argmax labels.

    M: genes x cells sparse (CSR). Returns (labels[n_qc], qc_mask, stats dict)."""
    M = M.tocsr()
    total = np.asarray(M.sum(0)).ravel().astype(float)        # per-cell UMI over ALL genes
    n_genes = np.asarray((M > 0).sum(0)).ravel()
    mt = np.array([str(s).upper().startswith("MT-") for s in sc_symbols])
    mito = np.asarray(M[mt].sum(0)).ravel().astype(float) if mt.any() else np.zeros_like(total)
    with np.errstate(divide="ignore", invalid="ignore"):
        mito_frac = np.where(total > 0, mito / total, 0.0)
    qc = (n_genes >= MIN_GENES) & (total >= MIN_COUNTS) & (mito_frac < MAX_MITO)
    idx = np.where(qc)[0]
    if MAXCELLS and len(idx) > MAXCELLS:
        idx = np.random.default_rng(0).choice(idx, MAXCELLS, replace=False)

    sym2row = {}
    for i, s in enumerate(sc_symbols):
        sym2row.setdefault(str(s), i)                         # first occurrence per symbol
    mrows = np.array([sym2row[g] for g in markers if g in sym2row])
    mkeep = np.array([g in sym2row for g in markers])
    Rmk = Rm[mkeep]                                           # markers_present x states

    Mm = M[mrows][:, idx].tocsc().astype(float)               # markers x cells_qc
    cp = Mm.multiply(1.0 / total[idx]).tocsr() * 1e4          # CP10k over markers
    X = np.log1p(cp.toarray()).T                              # cells x markers (dense, small)
    X = X - X.mean(1, keepdims=True)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    corr = X @ Rmk                                            # cells x states (Pearson)
    labels = corr.argmax(1)
    top = corr[np.arange(corr.shape[0]), labels]
    if corr.shape[1] > 1:
        second = np.partition(corr, -2, axis=1)[:, -2]
    else:
        second = np.zeros_like(top)
    stats = dict(n_matrix_columns=int(M.shape[1]),
                 n_nonempty_barcodes=int((total > 0).sum()),
                 n_cells=int(len(idx)),
                 med_genes=float(np.median(n_genes[idx])),
                 med_umis=float(np.median(total[idx])),
                 med_mito=float(np.median(mito_frac[idx])))
    return labels, idx, top, top - second, stats


def main():
    ref = np.load(REFERENCE, allow_pickle=True)
    sig = ref["sig"]
    rgenes = np.array([str(g) for g in ref["genes"]])
    cts = [str(c) for c in ref["celltypes"]]
    assert set(cts) == set(A.CELL_STATE_ORDER), "reference states != annotations.CELL_STATE_ORDER"

    specimens = sorted(d for d in glob.glob(os.path.join(SCRNA, "*")) if os.path.isdir(d))
    if not specimens:
        sys.exit(f"no specimen dirs under {SCRNA} -- run download_scrna.sh first")

    comp_rows, qc_rows, assignment_rows = {}, {}, []
    markers = Rm = None
    for sd in specimens:
        spec = os.path.basename(sd)
        t0 = time.time()
        mtx = glob.glob(os.path.join(sd, "matrix.mtx*"))[0]
        feat = glob.glob(os.path.join(sd, "features.tsv*"))[0]
        barcode_file = glob.glob(os.path.join(sd, "barcodes.tsv*"))[0]
        barcodes = read_lines(barcode_file)
        cols = read_features_symbols(feat)
        # pick the features column with best overlap to reference symbols
        best = max(range(len(cols)), key=lambda k: len(set(cols[k]) & set(rgenes)))
        sc_symbols = cols[best]
        if markers is None:                                   # markers fixed across specimens
            markers, Rm = build_markers(sig, rgenes, cts, set(sc_symbols))
            print(f"markers: {len(markers)} specificity genes across {len(cts)} states")
        M = mmread(mtx)                                       # genes x cells
        if M.shape[0] != len(sc_symbols):                    # some deposits are cells x genes
            M = M.T
        labels, idx, score, margin, st = type_cells(M, sc_symbols, markers, Rm)
        frac = pd.Series(0.0, index=cts)
        vc = pd.Series(labels).value_counts(normalize=True)
        for j, f in vc.items():
            frac[cts[j]] = f
        comp_rows["X" + spec] = frac                          # 'X'+BCLQ == bulk sample_id
        qc_rows["X" + spec] = st
        for cell_i, label, sc, mar in zip(idx, labels, score, margin):
            assignment_rows.append({
                "sample": "X" + spec,
                "barcode": barcodes[int(cell_i)] if int(cell_i) < len(barcodes) else str(cell_i),
                "cell_state": cts[int(label)],
                "pearson": float(sc),
                "margin": float(mar),
            })
        print(f"  {spec:8s} cells={st['n_cells']:6d}/{st['n_nonempty_barcodes']:7d}  "
              f"medUMI={st['med_umis']:.0f} medGenes={st['med_genes']:.0f} "
              f"mito={st['med_mito']:.0%}  ({time.time()-t0:.1f}s)  "
              f"top: {', '.join(f'{cts[j]}={f:.0%}' for j, f in list(vc.items())[:3])}")

    comp = pd.DataFrame(comp_rows).T[A.CELL_STATE_ORDER]
    comp.index.name = "sample"
    comp.to_csv(os.path.join(HERE, "sc_composition.csv"))
    pd.DataFrame(assignment_rows).to_csv(os.path.join(HERE, "sc_cell_assignments.csv.gz"),
                                         index=False)
    pd.DataFrame(qc_rows).T.to_csv(os.path.join(HERE, "sc_qc.csv"))
    print(f"\nsaved sc_composition.csv  ({comp.shape[0]} specimens x {comp.shape[1]} states)")


if __name__ == "__main__":
    main()
