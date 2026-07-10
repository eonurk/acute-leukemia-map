"""Project matched Leucegene scRNA cells onto Cordes-native states."""
from __future__ import annotations

import argparse
from pathlib import Path
import gzip
import glob
import time

import numpy as np
import pandas as pd
from scipy.io import mmread

HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent / "matched_sc_benchmark"
SCRNA = MATCHED / "scrna"
PER_TYPE = 200
MIN_GENES, MIN_COUNTS, MAX_MITO = 200, 500, 0.20


def read_lines(path: str | Path) -> list[str]:
    path = str(path)
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return [ln.rstrip("\n") for ln in fh]


def read_features_symbols(path: str | Path) -> list[np.ndarray]:
    rows = [ln.split("\t") for ln in read_lines(path)]
    return [np.array(c, dtype=object) for c in zip(*rows)]


def build_markers(sig: np.ndarray, rgenes: np.ndarray, sc_genes: set[str]) -> tuple[np.ndarray, np.ndarray]:
    shared = np.array(sorted(set(sc_genes) & set(rgenes)))
    rpos = {g: i for i, g in enumerate(rgenes)}
    Rs = sig[[rpos[g] for g in shared]]
    logR = np.log1p(Rs)
    keep = set()
    for j in range(Rs.shape[1]):
        spec = logR[:, j] - np.delete(logR, j, axis=1).max(1)
        keep.update(np.argsort(spec)[::-1][:PER_TYPE].tolist())
    markers = shared[sorted(keep)]
    mpos = {g: i for i, g in enumerate(shared)}
    Rm = np.log1p(Rs[[mpos[g] for g in markers]])
    Rm = Rm - Rm.mean(0, keepdims=True)
    Rm = Rm / (np.linalg.norm(Rm, axis=0, keepdims=True) + 1e-9)
    return markers, Rm


def type_cells(M, sc_symbols: np.ndarray, markers: np.ndarray, Rm: np.ndarray):
    M = M.tocsr()
    total = np.asarray(M.sum(0)).ravel().astype(float)
    n_genes = np.asarray((M > 0).sum(0)).ravel()
    mt = np.array([str(s).upper().startswith("MT-") for s in sc_symbols])
    mito = np.asarray(M[mt].sum(0)).ravel().astype(float) if mt.any() else np.zeros_like(total)
    mito_frac = np.where(total > 0, mito / total, 0.0)
    idx = np.where((n_genes >= MIN_GENES) & (total >= MIN_COUNTS) & (mito_frac < MAX_MITO))[0]

    sym2row = {}
    for i, s in enumerate(sc_symbols):
        sym2row.setdefault(str(s), i)
    present = np.array([g in sym2row for g in markers])
    rows = np.array([sym2row[g] for g in markers if g in sym2row])
    Rmk = Rm[present]
    Mm = M[rows][:, idx].tocsc().astype(float)
    cp = Mm.multiply(1.0 / total[idx]).tocsr() * 1e4
    X = np.log1p(cp.toarray()).T
    X = X - X.mean(1, keepdims=True)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    corr = X @ Rmk
    labels = corr.argmax(1)
    top = corr[np.arange(corr.shape[0]), labels]
    second = np.partition(corr, -2, axis=1)[:, -2]
    stats = {
        "n_matrix_columns": int(M.shape[1]),
        "n_nonempty_barcodes": int((total > 0).sum()),
        "n_cells": int(len(idx)),
        "med_genes": float(np.median(n_genes[idx])),
        "med_umis": float(np.median(total[idx])),
        "med_mito": float(np.median(mito_frac[idx])),
    }
    return labels, idx, top, top - second, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Project matched scRNA cells onto a Cordes reference.")
    ap.add_argument("--reference", type=Path, default=HERE / "reference_cordes_native.npz")
    ap.add_argument("--composition-out", type=Path,
                    default=HERE / "sc_composition_cordes_native.csv")
    ap.add_argument("--qc-out", type=Path, default=HERE / "sc_qc_cordes_native.csv")
    ap.add_argument("--assignments-out", type=Path,
                    default=HERE / "sc_cell_assignments_cordes_native.csv.gz")
    args = ap.parse_args()

    ref = np.load(args.reference, allow_pickle=True)
    sig = ref["sig"].astype(float)
    rgenes = np.array([str(g) for g in ref["genes"]])
    states = [str(s) for s in ref["celltypes"]]

    comp_rows, qc_rows, assignment_rows = {}, {}, []
    markers = Rm = None
    for sd in sorted(p for p in SCRNA.iterdir() if p.is_dir()):
        spec = sd.name
        t0 = time.time()
        feat = glob.glob(str(sd / "features.tsv*"))[0]
        mtx = glob.glob(str(sd / "matrix.mtx*"))[0]
        barcodes = read_lines(glob.glob(str(sd / "barcodes.tsv*"))[0])
        cols = read_features_symbols(feat)
        best = max(range(len(cols)), key=lambda k: len(set(cols[k]) & set(rgenes)))
        sc_symbols = cols[best]
        if markers is None:
            markers, Rm = build_markers(sig, rgenes, set(sc_symbols))
            print(f"markers: {len(markers)} Cordes-native specificity genes across {len(states)} states")
        M = mmread(mtx)
        if M.shape[0] != len(sc_symbols):
            M = M.T
        labels, idx, score, margin, st = type_cells(M, sc_symbols, markers, Rm)
        frac = pd.Series(0.0, index=states)
        vc = pd.Series(labels).value_counts(normalize=True)
        for j, f in vc.items():
            frac[states[int(j)]] = f
        sample = "X" + spec
        comp_rows[sample] = frac
        qc_rows[sample] = st
        for cell_i, label, sc, mar in zip(idx, labels, score, margin):
            assignment_rows.append({
                "sample": sample,
                "barcode": barcodes[int(cell_i)] if int(cell_i) < len(barcodes) else str(cell_i),
                "cordes_state": states[int(label)],
                "pearson": float(sc),
                "margin": float(mar),
            })
        print(f"  {spec:8s} cells={st['n_cells']:6d}/{st['n_nonempty_barcodes']:6d} "
              f"({time.time()-t0:.1f}s) top: "
              + ", ".join(f"{states[int(j)]}={f:.0%}" for j, f in list(vc.items())[:3]))
    pd.DataFrame(comp_rows).T.to_csv(args.composition_out)
    pd.DataFrame(qc_rows).T.to_csv(args.qc_out)
    pd.DataFrame(assignment_rows).to_csv(args.assignments_out, index=False)
    print(f"saved Cordes-native sc projection for {len(comp_rows)} specimens")


if __name__ == "__main__":
    main()
