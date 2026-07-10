"""Shared config for the STANDARD figure set: merged 35-state InstaPrism.

Everything downstream (fingerprint, comp-vs-intrinsic, skew, method heatmap) imports
these constants + loaders so the whole set is consistent on one reference/method.
InstaPrism on the merged BMM+thymus 35-state reference, run Cordes-style; it is the
most accurate method on this reference (matched no-thymic coarse 0.855 / fine 0.541).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# The per-method theta tables are small (~2 MB total) and are the only outputs of
# the R deconvolution runs that the figures consume, so they are vendored here
# rather than re-derived. Everything under theta_merged/ is tracked in git; the
# 500 MB of .mtx inputs that produced them are not. Rebuild them with the
# InstaPrism/MuSiC steps in README.md if the reference or bulk matrix changes.
THETA_DIR = HERE / "theta_merged"
THETA = {"InstaPrism": THETA_DIR / "instaprism_theta_merged.csv",
         "MuSiC": THETA_DIR / "music_theta_merged.csv",
         "NNLS": THETA_DIR / "nnls_theta_merged.csv"}
INTRINSIC_JSON = HERE / "comp_vs_intrinsic_merged.json"

STATE_ORDER = [
    ("HSC", "primitive"), ("MPP-MkEry", "primitive"), ("MPP-MyLy", "primitive"),
    ("LMPP", "primitive"), ("MLP", "primitive"), ("CLP", "primitive"), ("Cycling-Prog", "primitive"),
    ("GMP", "myeloid"), ("GMP-Neut", "myeloid"), ("GMP-Mono", "myeloid"), ("ProMono", "myeloid"),
    ("Mono", "myeloid"), ("EoBasoMast", "myeloid"), ("cDC", "myeloid"), ("pDC", "myeloid"),
    ("MEP", "ery/mega"), ("Early-Ery", "ery/mega"), ("Late-Ery", "ery/mega"), ("Mega", "ery/mega"),
    ("Pre-ProB", "B"), ("Pro-B", "B"), ("Pre-B", "B"), ("Immature-B", "B"), ("Mature-B", "B"), ("Plasma", "B"),
    ("CD4-Naive", "T/NK"), ("CD4-Mem", "T/NK"), ("Treg", "T/NK"), ("CD8-Naive", "T/NK"),
    ("CD8-Mem", "T/NK"), ("NK", "T/NK"), ("NK-CD56hi", "T/NK"),
    ("ETP-T", "thymic"), ("DN-T", "thymic"), ("DP-T", "thymic"),
]
STATES = [s for s, _ in STATE_ORDER]
STATE_LIN = [l for _, l in STATE_ORDER]
LIN_ORDER = ["primitive", "myeloid", "ery/mega", "B", "T/NK", "thymic"]
THYMIC = ["ETP-T", "DN-T", "DP-T"]
LYMPH_DIV = 19  # B onward is lymphoid
TIER_LABEL = {"AML entity": "AML entity", "MDR mutation": "AML MDS-related mut.",
              "MDS cytogenetics": "AML MDS cytogenetics", "B-ALL subtype": "B-ALL",
              "T-ALL subtype": "T-ALL"}
REF_TAG = "InstaPrism · merged BMM+thymus 35-state reference · n = 1,714"


def theta(method: str = "InstaPrism") -> pd.DataFrame:
    t = pd.read_csv(THETA[method], index_col=0)
    t = t[[c for c in STATES if c in t.columns]].astype(float)
    return t.div(t.sum(1), axis=0)


def meta() -> pd.DataFrame:
    return pd.read_csv(HERE / "method_comparison" / "bayesprism_composition.csv", index_col=0)


def intrinsic() -> dict:
    return {k: v["cell_intrinsic_frac"] for k, v in json.load(open(INTRINSIC_JSON)).items()}


def rows(filter_intrinsic: bool = True) -> pd.DataFrame:
    r = pd.read_csv(HERE / "method_comparison" / "aberration_rows.csv")
    r = r[r["name"] != "T-ALL"].reset_index(drop=True)  # drop coarse T-ALL (double-counts subtypes)
    r["samples"] = r["samples"].apply(ast.literal_eval)
    if filter_intrinsic:
        keys = set(intrinsic())
        r = r[r["name"].isin(keys)].reset_index(drop=True)
    return r


def mean_composition(t: pd.DataFrame, r: pd.DataFrame) -> np.ndarray:
    return np.vstack([t.loc[[s for s in row.samples if s in t.index]].mean().to_numpy()
                      for row in r.itertuples()])


def sublineage(m: pd.DataFrame) -> pd.Series:
    lin = m["lineage"].astype(str)
    is_tall = m["aberration"].astype(str) == "T-ALL"
    return pd.Series(np.where(lin == "AML", "AML", np.where(is_tall, "TALL", "BALL")), index=m.index)


def differential_composition(t: pd.DataFrame, r: pd.DataFrame) -> np.ndarray:
    """Δ mean fraction: carriers − same-sublineage background."""
    grp = sublineage(meta())
    out = []
    for row in r.itertuples():
        car = [s for s in row.samples if s in t.index]
        g = grp.loc[car[0]]
        bg = grp.index[(grp == g) & ~grp.index.isin(car)]
        out.append(t.loc[car].mean().to_numpy() - t.loc[[s for s in bg if s in t.index]].mean().to_numpy())
    return np.vstack(out)
