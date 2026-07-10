"""Select the information-optimal panel on the FULL corrected data (descriptive).

This panel is for interpretation/annotation only -- its accuracy is NOT reported
as a validated number (that comes from the per-fold LOCO frontier). Here we fit on
everything to get a single stable gene list to check against known AML biology.
"""
from __future__ import annotations
import os, sys, json
import numpy as np
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D
import quantize as Q
import featsel as S

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")


def main(b=2, n=25):
    d = D.load_dataset("corrected", "WHO_2022")
    X, y_str = d["X"], d["y"]
    y = LabelEncoder().fit_transform(y_str)
    nlev = 2 ** b
    q = Q.QuantileQuantizer(b).fit(X)
    Qx = q.transform(X)
    order, rel = S.mrmr_order(Qx, y, nlev, n_select=n, pool_size=800, beta=1.0)
    genes = d["genes"][order]
    relev = rel[order]
    panel = [dict(rank=i + 1, ensembl=str(g), ensembl_base=str(g).split(".")[0],
                  relevance_bits=float(r))
             for i, (g, r) in enumerate(zip(genes, relev))]
    with open(os.path.join(RESULTS, "panel.json"), "w") as f:
        json.dump(dict(b=b, n=n, panel=panel), f, indent=2)
    print(f"panel ({n} genes @ {b} bits), saved results/panel.json")
    for p in panel:
        print(f"  {p['rank']:2d}. {p['ensembl_base']:20s}  I(g;Y)={p['relevance_bits']:.3f} bits")
    # also emit just the base ids for annotation
    print("\nBASE_IDS=" + ",".join(p["ensembl_base"] for p in panel))


if __name__ == "__main__":
    main()
