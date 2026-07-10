"""Canonical biological annotations used across the acute-leukemia analyses.

This file is the vocabulary contract for the project.  Deconvolution outputs,
heatmaps, and composition-vs-intrinsic models should all use these names and
orders rather than redefining local cell-type or lesion-tier lists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# The current production composition matrix is built from
# acute_leukemia_map/reference_merged_fine.npz:
# BoneMarrowMap fine hematopoiesis states plus thymic T-development states.
CELL_STATE_ORDER = [
    "HSC",
    "MPP-MkEry",
    "MPP-MyLy",
    "LMPP",
    "MLP",
    "CLP",
    "Cycling-Prog",
    "GMP",
    "GMP-Neut",
    "GMP-Mono",
    "ProMono",
    "Mono",
    "EoBasoMast",
    "cDC",
    "pDC",
    "MEP",
    "Early-Ery",
    "Late-Ery",
    "Mega",
    "Pre-ProB",
    "Pro-B",
    "Pre-B",
    "Immature-B",
    "Mature-B",
    "Plasma",
    "ETP-T",
    "DN-T",
    "DP-T",
    "CD4-Naive",
    "CD4-Mem",
    "Treg",
    "CD8-Naive",
    "CD8-Mem",
    "NK",
    "NK-CD56hi",
]

# First B-lineage column in CELL_STATE_ORDER.  Used only for drawing a visual
# boundary between myeloid/erythroid/megakaryocytic states and lymphoid states.
LYMPHOID_START = CELL_STATE_ORDER.index("Pre-ProB")

CELL_STATE_GROUPS = {
    "stem/progenitor": ["HSC", "MPP-MkEry", "MPP-MyLy", "LMPP", "MLP", "CLP", "Cycling-Prog"],
    "granulocyte/monocyte": ["GMP", "GMP-Neut", "GMP-Mono", "ProMono", "Mono", "EoBasoMast"],
    "dendritic": ["cDC", "pDC"],
    "erythroid/megakaryocytic": ["MEP", "Early-Ery", "Late-Ery", "Mega"],
    "B-lineage": ["Pre-ProB", "Pro-B", "Pre-B", "Immature-B", "Mature-B", "Plasma"],
    "T-lineage": ["ETP-T", "DN-T", "DP-T", "CD4-Naive", "CD4-Mem", "Treg", "CD8-Naive", "CD8-Mem"],
    "NK": ["NK", "NK-CD56hi"],
}

CELL_STATE_FAMILY = {
    state: family
    for family, states in CELL_STATE_GROUPS.items()
    for state in states
}

TIER1_ENTITIES = [
    "PML-RARA",
    "CBFB-MYH11",
    "RUNX1-RUNX1T1",
    "KMT2A",
    "NUP98",
    "DEK-NUP214",
    "BCR_ABL1",
    "GATA2, MECOM",
    "NPM1",
    "CEBPA",
]

CYTO_FLAGS = ["complex", "minus7_del7q", "del5q", "i17q_del17p", "del12p", "del13q"]
CYTO_DISPLAY = {
    "complex": "complex karyotype",
    "minus7_del7q": "\u22127 / del(7q)",
    "del5q": "del(5q)",
    "i17q_del17p": "i(17q) / del(17p)",
    "del12p": "del(12p)",
    "del13q": "del(13q)",
}

ANNOTATION_TIERS = {
    "AML entity": {"order": 0, "color": "#e0872a"},
    "MDR mutation": {"order": 1, "color": "#c0562a"},
    "MDS cytogenetics": {"order": 2, "color": "#8a6d3b"},
    "B-ALL subtype": {"order": 3, "color": "#4C9BD4"},
    "T-ALL subtype": {"order": 4, "color": "#6c63c7"},
}

EXCLUDED_ALL_SUBTYPES = {"nan", "Unclassified BCP-ALL", "ALL_other"}

TALL_SUBTYPE_DISPLAY = {
    "TALLNOS": "T-ALL NOS",
    "TALLNEC": "T-ALL NEC",
    "TALLTAL1": "T-ALL TAL1",
    "TALLLMO1/2": "T-ALL LMO1/2",
    "TALLTLX3": "T-ALL TLX3",
    "TALLHOXA": "T-ALL HOXA",
    "TALLNKX2": "T-ALL NKX2",
    "TALLTLX1": "T-ALL TLX1",
    "TALLBCL11B": "T-ALL BCL11B",
    "TALLSPI1": "T-ALL SPI1",
}


def truthy(x) -> bool:
    return x is True or x == 1 or x == 1.0 or str(x) == "True"


def validate_composition(comp: pd.DataFrame) -> None:
    """Raise a clear error if a composition table is not on the canonical ontology."""
    missing = [c for c in ["lineage", "aberration", *CELL_STATE_ORDER] if c not in comp.columns]
    if missing:
        raise ValueError(
            "composition table is not on the canonical 35-state annotation; "
            f"missing columns: {missing}"
        )


def composition_matrix(comp: pd.DataFrame, view: str = "fine") -> tuple[np.ndarray, list[str]]:
    """Return composition features in a canonical order.

    view="fine" returns the 35-state matrix.  view="family" aggregates those
    states into seven biological families for compact summaries.
    """
    validate_composition(comp)
    if view == "fine":
        return comp[CELL_STATE_ORDER].to_numpy(float), list(CELL_STATE_ORDER)
    if view == "family":
        grouped = pd.DataFrame(index=comp.index)
        for family, states in CELL_STATE_GROUPS.items():
            grouped[family] = comp[states].sum(axis=1)
        return grouped.to_numpy(float), list(grouped.columns)
    raise ValueError(f"unknown composition view: {view}")
