"""NNLS deconvolution on the Cordes-native integrated BM+thymus ontology."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
MAP = HERE.parent
ROOT = MAP.parent
sys.path.insert(0, str(MAP))
from bulk_matrix import load_expanded_symbol_counts  # noqa: E402

PER_TYPE = 200


def cp10k(counts: np.ndarray) -> np.ndarray:
    return counts / (counts.sum(1, keepdims=True) + 1e-12) * 1e4


def main() -> None:
    ap = argparse.ArgumentParser(description="NNLS deconvolution on a Cordes reference.")
    ap.add_argument("--reference", type=Path, default=HERE / "reference_cordes_native.npz")
    ap.add_argument("--output", type=Path, default=HERE / "cordes_native_nnls_composition.csv")
    ap.add_argument("--per-state-markers", type=int, default=PER_TYPE)
    args = ap.parse_args()

    ref = np.load(args.reference, allow_pickle=True)
    sig = ref["sig"].astype(float)
    rgenes = np.array([str(g) for g in ref["genes"]])
    states = [str(s) for s in ref["celltypes"]]
    counts = load_expanded_symbol_counts()

    shared = np.array(sorted(set(counts.index) & set(rgenes)))
    rpos = {g: i for i, g in enumerate(rgenes)}
    Rs = sig[[rpos[g] for g in shared]]
    logR = np.log1p(Rs)
    keep = set()
    for j in range(len(states)):
        spec = logR[:, j] - np.delete(logR, j, axis=1).max(1)
        keep.update(np.argsort(spec)[::-1][:args.per_state_markers].tolist())
    markers = shared[sorted(keep)]
    mpos = {g: i for i, g in enumerate(shared)}
    Rm = Rs[[mpos[g] for g in markers]]
    B = cp10k(counts.loc[markers].to_numpy(float).T)
    w_g = 1.0 / np.sqrt(Rm.mean(1) + 1.0)
    Rm = Rm * w_g[:, None]
    B = B * w_g[None, :]

    W = np.zeros((B.shape[0], len(states)))
    for i in range(B.shape[0]):
        w, _ = nnls(Rm, B[i])
        W[i] = w / (w.sum() + 1e-12)
    out = pd.DataFrame(W, index=counts.columns, columns=states)
    out.index.name = "sample"
    out.to_csv(args.output)
    print(f"saved {args.output}  samples={len(out)} markers={len(markers)} states={len(states)} "
          f"per_state_markers={args.per_state_markers}")


if __name__ == "__main__":
    main()
