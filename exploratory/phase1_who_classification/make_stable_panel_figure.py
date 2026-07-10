"""Definitive panel figure: per-gene selection frequency (stability selection).

Bars = fraction of subsamples selecting each gene. The pi>=0.6 threshold defines
the reproducible panel; genes below it are the churning tail. Colored by known AML
biology; the pi=1.0 genes are the 100%-stable core.
"""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PI_THR = 0.6

SYM = {'ENSG00000253293':'HOXA10','ENSG00000249297':'LINC02174','ENSG00000120093':'HOXB3',
 'ENSG00000102854':'MSLN','ENSG00000254369':'HOXA-AS3','ENSG00000188626':'GOLGA8M',
 'ENSG00000170893':'TRH','ENSG00000173917':'HOXB2','ENSG00000139117':'CPNE8',
 'ENSG00000266392':'MIR4740','ENSG00000236939':'BAALC-AS2','ENSG00000122592':'HOXA7',
 'ENSG00000113140':'SPARC','ENSG00000143995':'MEIS1','ENSG00000172482':'AGXT',
 'ENSG00000105997':'HOXA3','ENSG00000070018':'LRP6','ENSG00000182742':'HOXB4',
 'ENSG00000169184':'MN1','ENSG00000188064':'WNT7B','ENSG00000078399':'HOXA9',
 'ENSG00000138080':'EMILIN1','ENSG00000167081':'PBX3','ENSG00000120075':'HOXB5',
 'ENSG00000122378':'PRXL2A'}
HOX = {'HOXA10','HOXB3','HOXB2','HOXA7','HOXA-AS3','HOXB4','HOXA3','HOXA9','HOXB5','MEIS1','PBX3'}
MARK = {'CPNE8','MSLN','TRH','BAALC-AS2','MN1','SPARC'}


def cat(sym):
    if sym in HOX: return "#4C72B0"
    if sym in MARK: return "#55A868"
    return "#B0B0B0"


def main():
    arr = np.load(os.path.join(RESULTS, "stable_pi.npy"), allow_pickle=True)
    top = arr[:22][::-1]  # ascending for horizontal bars
    syms = [SYM.get(e, e.split('ENSG')[-1][:6]) for e, _ in top]
    pis = [float(p) for _, p in top]
    cols = [cat(s) for s in syms]
    fig, ax = plt.subplots(figsize=(8, 8.5))
    ys = range(len(top))
    ax.barh(list(ys), pis, color=cols, alpha=0.9)
    for yi, (p, s) in enumerate(zip(pis, syms)):
        if p == 1.0:
            ax.text(p - 0.02, yi, "core", ha="right", va="center", fontsize=7.5,
                    color="white", weight="bold")
    ax.axvline(PI_THR, color="#C44E52", ls="--", lw=1.4)
    ax.text(PI_THR, len(top) - 0.3, f"  panel threshold π≥{PI_THR}", color="#C44E52",
            fontsize=9, va="top")
    ax.set_yticks(list(ys)); ax.set_yticklabels(syms, fontsize=9)
    ax.set_xlabel("selection frequency π  (fraction of 60 stratified subsamples)")
    ax.set_xlim(0, 1.05)
    n_panel = int((np.array([float(p) for _, p in arr]) >= PI_THR).sum())
    ax.set_title(f"Stability-selected panel — {n_panel} genes at π≥{PI_THR}\n"
                 "reproducible list with per-gene stability; colored by known AML biology",
                 fontsize=10.5)
    handles = [plt.Rectangle((0,0),1,1,color=c) for c in ["#4C72B0","#55A868","#B0B0B0"]]
    ax.legend(handles, ["HOX / MEIS1 / PBX3 axis","other known AML marker",
                        "not an established marker"], loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = os.path.join(RESULTS, "stable_panel.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)

    # attach symbols to the json panel
    d = json.load(open(os.path.join(RESULTS, "stable_panel.json")))
    for p in d["panel"]:
        p["symbol"] = SYM.get(p["ensembl"], p["ensembl"])
    n_hox = sum(1 for p in d["panel"] if p["symbol"] in HOX)
    n_mark = sum(1 for p in d["panel"] if p["symbol"] in MARK)
    d["biology"] = dict(hox_axis=n_hox, other_marker=n_mark,
                        pct_known=round(100*(n_hox+n_mark)/len(d["panel"])))
    json.dump(d, open(os.path.join(RESULTS, "stable_panel.json"), "w"), indent=2)
    print(f"panel: {len(d['panel'])} genes, {n_hox} HOX-axis + {n_mark} other markers "
          f"= {d['biology']['pct_known']}% known AML biology")
    print("100%-stable core:", [p["symbol"] for p in d["panel"] if p["selection_freq"]==1.0])


if __name__ == "__main__":
    main()
