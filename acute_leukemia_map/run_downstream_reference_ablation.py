"""Test whether a candidate reference changes held-out downstream conclusions.

Runs the existing composition-versus-intrinsic workflow against the isolated
NNLS outputs created by ``run_integrated_reference_ablation.py``.  It never
overwrites the production composition or write-up JSON.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "reference_ablation"


def run(name: str) -> Path:
    composition = OUT / f"{name}_nnls.csv"
    result = OUT / f"{name}_comp_vs_intrinsic.json"
    if not composition.exists():
        raise FileNotFoundError(f"Run run_integrated_reference_ablation.py first: {composition}")
    env = os.environ.copy()
    env.update({"COMPOSITION": str(composition), "OUT_COMP_VS_INTRINSIC": str(result)})
    subprocess.run([sys.executable, "comp_vs_intrinsic.py"], cwd=HERE, env=env, check=True)
    return result


def main() -> None:
    paths = {name: run(name) for name in ("production", "donor_integrated")}
    tables = {}
    for name, path in paths.items():
        with open(path) as f:
            tables[name] = pd.DataFrame.from_dict(json.load(f), orient="index")

    base, candidate = tables["production"], tables["donor_integrated"]
    common = base.index.intersection(candidate.index)
    metric_cols = ["auc_comp", "auc_both", "cell_intrinsic_frac"]
    delta = candidate.loc[common, metric_cols].subtract(base.loc[common, metric_cols])
    summary = pd.DataFrame([
        {"reference": "production", "targets": len(base),
         "mean_auc_comp": base.auc_comp.mean(), "mean_auc_both": base.auc_both.mean(),
         "mean_intrinsic_fraction": base.cell_intrinsic_frac.mean()},
        {"reference": "donor_integrated", "targets": len(candidate),
         "mean_auc_comp": candidate.auc_comp.mean(), "mean_auc_both": candidate.auc_both.mean(),
         "mean_intrinsic_fraction": candidate.cell_intrinsic_frac.mean()},
    ])
    summary.to_csv(OUT / "downstream_summary.csv", index=False)
    delta.rename(columns={c: f"delta_{c}" for c in delta}).join(base[["lineage", "tier", "n_pos"]]).to_csv(
        OUT / "downstream_per_target_delta.csv")
    print(summary.round(4).to_string(index=False))
    print(f"wrote {OUT / 'downstream_summary.csv'} and downstream_per_target_delta.csv")


if __name__ == "__main__":
    main()
