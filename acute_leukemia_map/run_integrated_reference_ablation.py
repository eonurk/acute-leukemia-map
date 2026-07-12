"""Run and score NNLS with the production and donor-integrated references.

Outputs are isolated under ``reference_ablation/``. The matched single-cell
census and AML thymic leakage are the primary readouts; a change in the bulk
map alone is not counted as an improvement.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "reference_ablation"
sys.path.insert(0, str(ROOT / "src"))
import annotations as A  # noqa: E402

STATES = list(A.CELL_STATE_ORDER)
THYMIC = ["ETP-T", "DN-T", "DP-T"]
POSSIBLE = [s for s in STATES if s not in THYMIC]


def pair_metrics(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    r = np.corrcoef(truth, pred)[0, 1] if truth.std() and pred.std() else np.nan
    rmse = float(np.sqrt(np.mean((truth - pred) ** 2)))
    jsd = float(jensenshannon(truth + 1e-12, pred + 1e-12) ** 2)
    return {"pearson": float(r), "rmse": rmse, "jsd": jsd}


def run(ref: str, out: Path) -> None:
    env = os.environ.copy()
    env.update({"REF": ref, "OUT_COMPOSITION": str(out)})
    subprocess.run([sys.executable, "deconvolve.py"], cwd=HERE, env=env, check=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    refs = {"production": "reference_merged_fine.npz",
            "donor_integrated": "reference_donor_integrated_fine.npz"}
    outputs = {name: OUT / f"{name}_nnls.csv" for name in refs}
    for name, ref in refs.items():
        run(ref, outputs[name])

    truth = pd.read_csv(HERE / "matched_sc_benchmark" / "sc_composition.csv", index_col=0)[STATES]
    rows = []
    for name, path in outputs.items():
        comp = pd.read_csv(path, index_col=0)
        aml = comp[comp.lineage.eq("AML")]
        shared = truth.index.intersection(comp.index)
        per = []
        for sample in shared:
            t = truth.loc[sample, POSSIBLE].to_numpy(float); t /= t.sum()
            p = comp.loc[sample, POSSIBLE].to_numpy(float); p /= p.sum()
            per.append(pair_metrics(t, p))
        rows.append({"reference": name, "matched_n": len(shared),
                     "matched_pearson": np.nanmean([x["pearson"] for x in per]),
                     "matched_rmse": np.mean([x["rmse"] for x in per]),
                     "matched_jsd": np.mean([x["jsd"] for x in per]),
                     "aml_mean_thymic_mass": float(aml[THYMIC].sum(axis=1).mean())})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"wrote {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()
