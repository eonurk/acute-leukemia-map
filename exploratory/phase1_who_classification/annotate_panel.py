"""Attach gene symbols + known-AML-marker annotation to the selected panel,
and render results/panel.png (Figure 4).

Symbols were resolved via mygene.info (Ensembl -> symbol). The known-marker flags
encode established AML biology so we can state how much of the panel is
recognizable a priori -- recovering it from a pure information objective is the
validation.
"""
from __future__ import annotations
import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")

SYMBOL = {
    "ENSG00000253293": "HOXA10", "ENSG00000249297": "LINC02174",
    "ENSG00000120093": "HOXB3", "ENSG00000102854": "MSLN",
    "ENSG00000254369": "HOXA-AS3", "ENSG00000188626": "GOLGA8M",
    "ENSG00000170893": "TRH", "ENSG00000173917": "HOXB2",
    "ENSG00000139117": "CPNE8", "ENSG00000266392": "MIR4740",
    "ENSG00000236939": "BAALC-AS2", "ENSG00000122592": "HOXA7",
    "ENSG00000113140": "SPARC", "ENSG00000143995": "MEIS1",
    "ENSG00000172482": "AGXT", "ENSG00000105997": "HOXA3",
    "ENSG00000070018": "LRP6", "ENSG00000182742": "HOXB4",
    "ENSG00000169184": "MN1", "ENSG00000188064": "WNT7B",
    "ENSG00000078399": "HOXA9", "ENSG00000138080": "EMILIN1",
    "ENSG00000167081": "PBX3", "ENSG00000120075": "HOXB5",
    "ENSG00000122378": "PRXL2A",
}

# established AML relevance categories
HOX_AXIS = {"HOXA10", "HOXB3", "HOXA-AS3", "HOXB2", "HOXA7", "HOXA3", "HOXB4",
            "HOXA9", "HOXB5", "MEIS1", "PBX3"}  # HOX/MEIS/PBX differentiation program
AML_MARKER = {"MN1", "BAALC-AS2", "CPNE8", "SPARC", "TRH", "MSLN"}  # known AML markers


def category(sym):
    if sym in HOX_AXIS:
        return "HOX / MEIS1 / PBX3 axis", "#4C72B0"
    if sym in AML_MARKER:
        return "other known AML marker", "#55A868"
    return "not an established marker", "#B0B0B0"


def main():
    d = json.load(open(os.path.join(RESULTS, "panel.json")))
    rows = []
    for p in d["panel"]:
        sym = SYMBOL.get(p["ensembl_base"], p["ensembl_base"])
        cat, col = category(sym)
        rows.append((p["rank"], sym, p["relevance_bits"], cat, col))
        p["symbol"] = sym
        p["category"] = cat
    json.dump(d, open(os.path.join(RESULTS, "panel_annotated.json"), "w"), indent=2)

    n_hox = sum(1 for r in rows if "HOX" in r[3])
    n_mark = sum(1 for r in rows if "other known" in r[3])
    print(f"panel of {len(rows)} genes: {n_hox} on HOX/MEIS1/PBX3 axis, "
          f"{n_mark} other known AML markers, "
          f"{len(rows)-n_hox-n_mark} unannotated "
          f"-> {100*(n_hox+n_mark)//len(rows)}% recognizable AML biology")

    rows_sorted = sorted(rows, key=lambda r: r[2])  # by relevance for the plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ys = range(len(rows_sorted))
    ax.barh(list(ys), [r[2] for r in rows_sorted],
            color=[r[4] for r in rows_sorted], alpha=0.9)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r[1] for r in rows_sorted], fontsize=9)
    ax.set_xlabel("individual diagnostic information  I(gene ; WHO class)  [bits]")
    ax.set_title("Information-optimal 25-gene panel @ 2 bits\n"
                 "(selected purely by information; colored by known AML biology)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
               ["#4C72B0", "#55A868", "#B0B0B0"]]
    ax.legend(handles, ["HOX / MEIS1 / PBX3 axis", "other known AML marker",
                        "not an established marker"], loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = os.path.join(RESULTS, "panel.png")
    fig.savefig(out, dpi=150)
    print("wrote", out, "and results/panel_annotated.json")


if __name__ == "__main__":
    main()
