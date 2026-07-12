"""Score MuSiC/InstaPrism native-reference ablations without touching write-up data."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
import annotations as A  # noqa: E402

OUT = HERE / "reference_ablation"
THYMIC = ["ETP-T", "DN-T", "DP-T"]
POSSIBLE = [x for x in A.CELL_STATE_ORDER if x not in THYMIC]
METHODS = {
    "MuSiC": {
        "production": ROOT / "acute_leukemia_map" / "writeup_pipeline" / "theta_merged" / "music_theta_merged.csv",
        "donor_integrated": OUT / "donor_integrated_native" / "music" / "music_theta_donor_integrated.csv",
    },
    "InstaPrism": {
        "production": ROOT / "acute_leukemia_map" / "writeup_pipeline" / "theta_merged" / "instaprism_theta_merged.csv",
        "donor_integrated": OUT / "donor_integrated_native" / "instaprism" / "instaprism_theta_donor_integrated.csv",
    },
}


def main() -> None:
    truth = pd.read_csv(HERE / "matched_sc_benchmark" / "sc_composition.csv", index_col=0)[POSSIBLE]
    rows = []
    for method, refs in METHODS.items():
        for reference, path in refs.items():
            comp = pd.read_csv(path, index_col=0).reindex(columns=A.CELL_STATE_ORDER, fill_value=0.0)
            shared = truth.index.intersection(comp.index)
            score = []
            for sample in shared:
                t = truth.loc[sample].to_numpy(float); t /= t.sum()
                p = comp.loc[sample, POSSIBLE].to_numpy(float); p /= p.sum()
                score.append((np.corrcoef(t, p)[0, 1], np.sqrt(np.mean((t - p) ** 2)),
                              jensenshannon(t + 1e-12, p + 1e-12) ** 2))
            aml = comp.loc[comp.index.intersection(
                pd.read_csv(HERE / "composition.csv", index_col=0).query("lineage == 'AML'").index
            )]
            rows.append({"method": method, "reference": reference, "matched_n": len(shared),
                         "matched_pearson": np.nanmean([x[0] for x in score]),
                         "matched_rmse": np.mean([x[1] for x in score]),
                         "matched_jsd": np.mean([x[2] for x in score]),
                         "aml_mean_thymic_mass": aml[THYMIC].sum(axis=1).mean()})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "native_method_summary.csv", index=False)
    print(result.round(4).to_string(index=False))
    print(f"wrote {OUT / 'native_method_summary.csv'}")


if __name__ == "__main__":
    main()
