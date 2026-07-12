"""Run the held-out composition/intrinsic analysis for InstaPrism reference variants."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "reference_ablation"
SOURCES = {
    "production": HERE / "writeup_pipeline" / "theta_merged" / "instaprism_theta_merged.csv",
    "donor_integrated": OUT / "donor_integrated_native" / "instaprism" / "instaprism_theta_donor_integrated.csv",
}


def main() -> None:
    meta = pd.read_csv(HERE / "composition.csv", index_col=0)
    for name, path in SOURCES.items():
        theta = pd.read_csv(path, index_col=0)
        comp = meta.drop(columns=[c for c in theta.columns if c in meta], errors="ignore").join(theta, how="inner")
        staged = OUT / f"instaprism_{name}_composition.csv"
        result = OUT / f"instaprism_{name}_comp_vs_intrinsic.json"
        comp.to_csv(staged)
        env = os.environ.copy()
        env.update({"COMPOSITION": str(staged), "OUT_COMP_VS_INTRINSIC": str(result)})
        subprocess.run([sys.executable, "comp_vs_intrinsic.py"], cwd=HERE, env=env, check=True)
        print(f"wrote {staged} and {result}")


if __name__ == "__main__":
    main()
