"""Canonical per-sample molecular-lesion labels for AML — the foundation layer.

Every downstream lesion-level analysis builds on the table this produces. It
decomposes the WHO-2022 diagnosis into the underlying *defining lesions*:

  tier 1  recurrent genetic abnormalities (fusions) + NPM1 + CEBPA   [from WHO_2022]
  tier 2  8 myelodysplasia-related gene mutations                    [from aberrations_oh.csv]
  tier 3  MDS-related cytogenetic abnormalities                      [parsed from karyotyping]

Output (data/lesion_labels.csv): one row per sample with the full multi-label
lesion profile plus a single `primary_entity`. Downstream code targets any column
(e.g. `mut_SRSF2`, `cyto_del5q`) or the primary entity.

Honesty notes:
  * mutation calls are 0 / 1 / <NA> (NA = gene not assessed) — NA is preserved,
    not silently turned into 0, so per-gene analyses can drop unknowns.
  * cytogenetic parsing of free-text ISCN is heuristic; `karyo_parseable` flags
    samples with a usable karyotype, and `cyto_*` are <NA> when unparseable.
"""

from __future__ import annotations
import os, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AML = os.path.join(ROOT, "RNA-seq", "AML")
OUT = os.path.join(ROOT, "data", "lesion_labels.csv")

# ---- WHO-2022 tier-1 recurrent genetic abnormalities (as they appear in WHO_2022) ----
FUSION_CLASSES = ["PML-RARA", "CBFB-MYH11", "RUNX1-RUNX1T1", "KMT2A", "NUP98",
                  "DEK-NUP214", "BCR_ABL1", "GATA2, MECOM"]
NPM1_CLASS, CEBPA_CLASS = "NPM1", "CEBPA_bZIP_indel"
NON_DIAGNOSTIC = {"Inconclusive", "AML, no RGA found", "AML, rare RGA"}

# ---- tier-2 myelodysplasia-related gene mutations (WHO 2022) ----
MDR_GENES = ["ASXL1", "BCOR", "EZH2", "SF3B1", "SRSF2", "STAG2", "U2AF1", "ZRSR2"]


# ---------------------------------------------------------------------------
# cytogenetics: parse ISCN free text into WHO MDS-related lesion flags
# ---------------------------------------------------------------------------
_UNPARSEABLE = {"", "na", "nd", "failed", "no metaphases", "not done",
                "no result", "unknown", "n/a"}


def parse_karyotype(kstr):
    """Return dict of MDS-related cytogenetic flags, or all-None if unparseable."""
    keys = ["del5q", "minus7_del7q", "del11q", "del12p", "del13q",
            "i17q_del17p", "del20q", "idicX", "complex"]
    if not isinstance(kstr, str) or kstr.strip().lower() in _UNPARSEABLE:
        return {k: None for k in keys} | {"parseable": False, "n_abn": None}

    s = re.sub(r"\[[^\]]*\]", "", kstr)          # drop clone sizes [20]
    clones = [c for c in s.split("/") if c.strip()]
    flags = {k: False for k in keys}
    max_abn = 0
    for clone in clones:
        toks = [t.strip() for t in clone.split(",") if t.strip()]
        abns = toks[2:] if len(toks) >= 2 else []   # drop ploidy + sex
        max_abn = max(max_abn, len(abns))
        joined = ",".join(abns)
        if re.search(r"(^|,)-5($|,)|del\(5\)\(q|del\(5q", joined): flags["del5q"] = True
        if re.search(r"(^|,)-7($|,)|del\(7\)\(q|del\(7q|der\(7", joined): flags["minus7_del7q"] = True
        if re.search(r"del\(11\)\(q|del\(11q", joined): flags["del11q"] = True
        if re.search(r"del\(12\)\(p|del\(12p|t\(12;", joined): flags["del12p"] = True
        if re.search(r"del\(13\)\(q|del\(13q|(^|,)-13($|,)", joined): flags["del13q"] = True
        if re.search(r"i\(17\)\(q|del\(17\)\(p|del\(17p|(^|,)-17($|,)", joined): flags["i17q_del17p"] = True
        if re.search(r"del\(20\)\(q|del\(20q", joined): flags["del20q"] = True
        if re.search(r"idic\(X", joined): flags["idicX"] = True
    flags["complex"] = max_abn >= 3
    flags["parseable"] = True
    flags["n_abn"] = max_abn
    return flags


# ---------------------------------------------------------------------------
# assemble the canonical table
# ---------------------------------------------------------------------------
def _mut_value(v):
    if v in ("1", 1): return 1
    if v in ("0", 0): return 0
    return np.nan  # "NA"


def build_labels(save=True) -> pd.DataFrame:
    meta = pd.read_csv(os.path.join(AML, "meta.csv"))
    ab = pd.read_csv(os.path.join(AML, "aberrations", "aberrations_oh.csv"), index_col=0)

    rows = []
    for _, m in meta.iterrows():
        s = m["sample_id"]
        who = str(m["WHO_2022"])
        rec = {"sample_id": s, "cohort": m["study"], "who_2022": who}

        # tier 2: MDR mutations (preserve NA)
        for g in MDR_GENES:
            rec[f"mut_{g}"] = _mut_value(ab.at[s, g]) if (s in ab.index and g in ab.columns) else np.nan
        mut_vals = [rec[f"mut_{g}"] for g in MDR_GENES]
        rec["n_mdr_mut"] = int(np.nansum([v == 1 for v in mut_vals]))
        rec["any_mdr_mut"] = rec["n_mdr_mut"] > 0

        # tier 3: cytogenetics
        cyto = parse_karyotype(m.get("karyotyping"))
        for k in ["del5q", "minus7_del7q", "del11q", "del12p", "del13q",
                  "i17q_del17p", "del20q", "idicX", "complex"]:
            rec[f"cyto_{k}"] = cyto[k]
        rec["karyo_parseable"] = cyto["parseable"]
        rec["any_mdr_cyto"] = (cyto["parseable"] and
                               any(cyto[k] for k in ["del5q", "minus7_del7q", "del11q",
                                   "del12p", "del13q", "i17q_del17p", "del20q", "idicX", "complex"]))

        # primary entity (WHO-2022 precedence)
        if who in FUSION_CLASSES:
            pe = who
        elif who == NPM1_CLASS:
            pe = "NPM1"
        elif who == CEBPA_CLASS:
            pe = "CEBPA"
        elif who == "AML-MRC":
            pe = "AML-MR"
        elif who in NON_DIAGNOSTIC:
            pe = "unclassified"
        else:
            pe = who
        rec["primary_entity"] = pe
        rec["is_tier1"] = pe in ([c for c in FUSION_CLASSES] + ["NPM1", "CEBPA"])
        rows.append(rec)

    df = pd.DataFrame(rows)
    if save:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        df.to_csv(OUT, index=False)
    return df


def load_labels() -> pd.DataFrame:
    if not os.path.exists(OUT):
        return build_labels()
    return pd.read_csv(OUT)


if __name__ == "__main__":
    df = build_labels()
    print(f"wrote {OUT}  ({len(df)} samples, {df.shape[1]} columns)\n")
    print("primary_entity distribution:")
    print(df["primary_entity"].value_counts().to_string())
    print("\nMDR mutation carriers (n):")
    print({g: int(df[f"mut_{g}"].sum()) for g in MDR_GENES})
    mr = df[df.primary_entity == "AML-MR"]
    print(f"\nAML-MR (n={len(mr)}): {mr.any_mdr_mut.sum()} mutation+, "
          f"{mr.any_mdr_cyto.sum()} cytogenetic+, "
          f"{(~mr.any_mdr_mut & ~mr.any_mdr_cyto).sum()} neither (NOS/history)")
