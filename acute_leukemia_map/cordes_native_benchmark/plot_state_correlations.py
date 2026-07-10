"""Inspect redundancy among the 27 Cordes GA2 NNLS reference states.

The displayed matrix is the Pearson correlation of the *effective* NNLS
reference signatures: the same state-specific markers and gene weights used by
``deconvolve_cordes_native_nnls.py``.  It is therefore appropriate for deciding
which states are indistinguishable to the deconvolution, rather than merely
similar in an unweighted transcriptome-wide comparison.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


HERE = Path(__file__).resolve().parent
PER_STATE = 200


def effective_reference(reference: Path) -> tuple[np.ndarray, list[str], int]:
    ref = np.load(reference, allow_pickle=True)
    sig = ref["sig"].astype(float)
    states = [str(s) for s in ref["celltypes"]]
    log_sig = np.log1p(sig)
    marker_idx: set[int] = set()
    for j in range(sig.shape[1]):
        specificity = log_sig[:, j] - np.delete(log_sig, j, axis=1).max(axis=1)
        marker_idx.update(np.argsort(specificity)[::-1][:PER_STATE].tolist())
    marker_idx = np.array(sorted(marker_idx))
    effective = sig[marker_idx]
    weight = 1.0 / np.sqrt(effective.mean(axis=1) + 1.0)
    return effective * weight[:, None], states, len(marker_idx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, default=HERE / "reference_cordes_native.npz")
    ap.add_argument("--output-prefix", type=Path, default=HERE / "ga2_state_correlation")
    ap.add_argument("--merge-threshold", type=float, default=0.85)
    args = ap.parse_args()

    X, states, n_markers = effective_reference(args.reference)
    corr = np.corrcoef(X.T)
    corr = np.clip(corr, -1.0, 1.0)
    distance = 1.0 - corr
    np.fill_diagonal(distance, 0.0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="average"))
    ordered_states = [states[i] for i in order]
    ordered_corr = corr[np.ix_(order, order)]

    out_csv = args.output_prefix.with_suffix(".csv")
    pd.DataFrame(corr, index=states, columns=states).to_csv(out_csv)

    pairs = []
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            if corr[i, j] >= args.merge_threshold:
                pairs.append({"state_1": states[i], "state_2": states[j], "correlation": corr[i, j]})
    pairs_df = pd.DataFrame(pairs, columns=["state_1", "state_2", "correlation"])
    pairs_df = pairs_df.sort_values("correlation", ascending=False)
    pairs_csv = args.output_prefix.with_name(args.output_prefix.name + "_merge_candidates").with_suffix(".csv")
    pairs_df.to_csv(pairs_csv, index=False)

    fig, ax = plt.subplots(figsize=(12.2, 10.5))
    im = ax.imshow(ordered_corr, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(ordered_states)))
    ax.set_xticklabels(ordered_states, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(ordered_states)))
    ax.set_yticklabels(ordered_states, fontsize=8)
    for i in range(len(ordered_states)):
        for j in range(len(ordered_states)):
            if i < j and ordered_corr[i, j] >= args.merge_threshold:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, edgecolor="#111111", lw=.65))
    fig.colorbar(im, ax=ax, fraction=.035, pad=.02, label="Pearson correlation of effective NNLS signatures")
    ax.set_title(f"Cordes GA2 reference: state redundancy ({len(states)} states; {n_markers} NNLS markers)", loc="left")
    fig.tight_layout()
    out_png = args.output_prefix.with_suffix(".png")
    fig.savefig(out_png, dpi=180)

    print(f"wrote {out_png}")
    print(f"wrote {out_csv}")
    print(f"wrote {pairs_csv}  ({len(pairs_df)} pairs at r >= {args.merge_threshold:.2f})")
    print(pairs_df.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
