# A pan–acute-leukemia differentiation map — and what each aberration encodes beyond it

Two linked questions about acute-leukemia bulk transcriptomes:

1. **What differentiation state does each genetic aberration impose?** — deconvolve every
   AML *and* ALL bulk sample onto one fine single-cell reference, so each molecular subtype
   gets a differentiation *identity* (which normal hematopoietic state its leukemic cells
   resemble).
2. **Is a subtype's signature just that state, or a program beyond it?** — the
   *cell-intrinsic* layer: how much of each aberration's detectability survives conditioning
   on its differentiation composition.

Built for **Built with Claude: Life Sciences** (Cerebral Valley × Gladstone).

![the map](acute_leukemia_map/skew_heatmap.png)

---

## Part 1 — the acute-leukemia map

**Data — ~1,714 acute leukemias, AML + ALL on one matrix.**
1,236 AML (Severens et al. AMLmap, 5 cohorts) + 328 B/T-ALL (GSE227832) + ~150 St. Jude
diagnosis T-ALL (one-per-subject). Assembled in gene-symbol space by
`acute_leukemia_map/bulk_matrix.py` so every method sees the same universe.

**Reference — BM + thymus, fine resolution.**
BoneMarrowMap (Zeng et al.; 263k bone-marrow cells, fine hematopoiesis: HSPC ladder,
GMP-Neut/promyelocyte, Pre-ProB→Pre-B→Immature-B, Megakaryocyte, T-cell subsets) **+ the
Park thymus atlas** (ETP → DN → DP thymocyte states, so **T-ALL has a real early-T arrest to
land on** — the marrow reference alone lacks T-precursors). The 35 canonical states live in
`src/annotations.py` (`CELL_STATE_ORDER`); see `ANNOTATIONS.md`.

**Subtypes — molecular-lesion granularity (~30), not lumped classes.**
AML = 10 tier-1 entities + 8 MDR mutations (STAG2/BCOR/SRSF2/ASXL1/U2AF1/SF3B1/EZH2/ZRSR2)
+ 6 MDS cytogenetics; ALL = HeH, ETV6::RUNX1, T-ALL, KMT2A-r, TCF3::PBX1, PAX5alt,
BCR::ABL1, iAMP21, hypodiploidy. `src/lesions.py` → `data/lesion_labels.csv`.

**What the map shows (`make_map.py`, three panels):**
- **A — identity:** PML-RARA → GMP-Neut (promyelocyte/APL), CEBPA → progenitor,
  CBFB-MYH11/NPM1/KMT2A → monocytic, RUNX1-RUNX1T1/GATA2-MECOM → immature; MDR mutations →
  stem-like; B-ALL subtypes → the Pro-B/Pre-B ladder (TCF3::PBX1 → Pre-B, textbook);
  del(5q) → Megakaryocyte; **T-ALL → thymic DP-T/DN-T**.
- **B — subtle differences:** each state z-scored across aberrations, so driver-to-driver
  fingerprints (STAG2 vs BCOR vs SRSF2 …) become visible instead of all reading "stem/mono".
- **C — cell-intrinsic fraction** (Part 2), on the *same* composition.

### The method benchmark is itself a result

Three deconvolution tools on the identical bulk + reference:

| method | type | on this task |
|---|---|---|
| **NNLS (marker projection)** | similarity / projection | **crisp identity** — APL→GMP-Neut, T-ALL→DP-T, subtle driver differences. *Production method.* |
| **InstaPrism / BayesPrism** | Bayesian mixture | strong T-ALL lineage mass with Cordes thymus states; still spreads AML signal unless the reference contains malignant cells |
| **MuSiC (plain, 35 states)** | mixture + cross-subject weighting | works after matching the AML-paper-style plain `music_prop(..., normalize=FALSE)` path and marker-restricted inputs; tree-guided MuSiC was the misleading run |

**The mechanistic takeaway:** mapping a *mostly-malignant* bulk onto a *normal* reference is a
**projection** question ("which state does it resemble"), not a **mixture** question ("what
fraction is each normal cell type"). NNLS remains the crisp identity projection; plain MuSiC now
tracks AML expected lineage mass similarly to NNLS and improves over the tree-guided run. The
rigorous-mixture answer still needs malignant cells in the reference (`export_instaprism_scatlas.py`),
which exists for AML but not for ALL — hence the asymmetry.

**Honest caveats:** the thymus is a second dataset, so the DP-T state bleeds a roughly-uniform
~15–25% into non-T-ALL samples (batch) — visible in panel A, removed by panel B's z-score.
Composition is a resemblance, not a purity estimate.

---

## Part 2 — cell-intrinsic vs compositional

For each aberration: is its bulk signature explained by its differentiation composition, or does
expression carry a residual program *beyond* it? Held-out, per aberration:
`cell-intrinsic gain = AUC(composition + expression) − AUC(composition)`
(`acute_leukemia_map/comp_vs_intrinsic.py`, on the map's 35-state composition).

- **The fusions are compositional** — PML-RARA 4%, RUNX1-RUNX1T1 11%, CEBPA 10% cell-intrinsic:
  their identity *is* the signature (redundant with flow cytometry).
- **The MDR mutations are cell-intrinsic** — BCOR ~76%, STAG2 ~74%, ASXL1 ~70%, SRSF2, plus
  NPM1/NUP98: a program *not* reducible to differentiation state. This is where a transcriptomic
  assay adds information a cell-type readout can't.

### Single-cell validation & the flow-complement (AML, original arc)

The bulk split was first established AML-only and validated at single-cell resolution:
- **CloneTracer** (Beneyto-Calabuig et al.; 62,394 genotyped cells): within a fixed cell type,
  genotype-defined leukemic status is detectable from expression — 0.84 in blasts, 0.62 in
  monocytes, and **at chance in lymphoid bystanders (NK 0.50, B 0.55)** — the negative control
  that rules out batch (`run_sc_cellintrinsic.py`).
- **The flow-complement** (`run_flow_complement.py`): the information RNA adds beyond flow is
  real but diffuse (~104 genes / 208 bits, mostly lesion-specific); NPM1 is the cheapest real
  complement (+0.10 AUC at 2 genes).
- Coverage limits: STAG2/NUP98 have no genotyped single cells; BCOR/SRSF2 cross-donor tests fail
  a sex/batch control. Only NPM1 (clean) and SF3B1 (subtle) have clean per-cell genotype — which
  is why the single-cell arm proves the *concept*, not every driver.

---

## Annotation contract

One source of truth for vocabulary: **`src/annotations.py`** (35 cell states + five lesion
tiers: `AML entity`, `MDR mutation`, `MDS cytogenetics`, `B-ALL subtype`, `T-ALL subtype`). Downstream analyses use
`annotations.CELL_STATE_ORDER`; don't reintroduce older coarse vocabularies. Details in
`ANNOTATIONS.md`.

## Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.13. The R steps (InstaPrism, MuSiC) are optional — see *Data layout*.

## Data layout

Raw data and the large single-cell objects are **not** in git. Every script resolves
them through one module, `src/paths.py`, which reads environment variables and falls
back to `<repo>/data/external/`:

| variable | holds | default |
|---|---|---|
| `AML_DATA_ROOT` | base for all of the below | `data/external/` |
| `AML_BMM_WORK` | `bmm.h5ad` + per-method deconvolution runs | `$AML_DATA_ROOT/bmm` |
| `AML_SCATLAS` | `aml_scatlas.h5ad`, `ens2sym.parquet` | `$AML_DATA_ROOT/scatlas` |
| `AML_CLONETRACER` | CloneTracer genotyped cells | `$AML_DATA_ROOT/clonetracer` |
| `AML_RNASEQ` | bulk count matrices | `<repo>/RNA-seq` |

Point them wherever the data lives:

```bash
export AML_DATA_ROOT=/Volumes/scratch/aml     # or symlink data/external/* yourself
```

A missing input raises a `FileNotFoundError` naming the variable to set, rather
than failing deep inside a loader.

**Most of the write-up does not need any of this.** The three per-method θ tables the
figures consume are vendored in `acute_leukemia_map/cordes_native_benchmark/theta_merged/`
(~2 MB), and the fitted results are committed as JSON/CSV. Ten of the twelve write-up
scripts therefore run on a clean clone with nothing but `requirements.txt`.

The two exceptions refit models on gene expression, so they need the bulk counts
(`$AML_RNASEQ`) and, for the Ensembl→symbol map, `$AML_SCATLAS`:

- `comp_vs_intrinsic_merged.py` → `comp_vs_intrinsic_merged.json` *(committed)*
- `story_completion_expression.py` → `story_residual_program_*.csv` *(committed)*

Skip both and the figures still build from the committed outputs. R (InstaPrism,
MuSiC) is only needed to regenerate `theta_merged/`.

## Reproduce

### The write-up (no external data, no R)

```bash
cd acute_leukemia_map/cordes_native_benchmark
python3 comp_vs_intrinsic_merged.py           # comp_vs_intrinsic_merged.json
python3 figure_skew_heatmap_merged.py         # the differentiation map (Part 3)
python3 figure_comp_vs_intrinsic_final_merged.py
python3 figure_composition_fingerprint_merged.py
python3 figure_method_heatmap_merged.py
python3 figure_matched_percelltype_merged.py
python3 figure_matched_persample_coarse_merged.py
python3 story_completion_expression.py        # residual-program figure + tables
python3 story_completion_stats.py             # stability / uncertainty / pan-lineage
python3 figure_part4_summary.py

python3 export_figure_data.py                 # distill_writeup/data/{intrinsic,matched}.js
python3 export_persample_composition.py       # distill_writeup/data/persample.js
```

Then open `distill_writeup/index.html`. The interactive figures render client-side
from `distill_writeup/data/*.js`; the PNG/PDF under `distill_writeup/figures/` are
the static equivalents.

### Full pipeline (needs the data roots above)

```bash
python3 src/lesions.py                              # data/lesion_labels.csv (AML lesion labels)

# --- the acute-leukemia map ---
python3 acute_leukemia_map/build_fine_reference.py   # reference_bmm_fine.npz  (BMM fine states)
python3 acute_leukemia_map/build_merged_reference.py # reference_merged_fine.npz (+ thymic T-dev)
python3 acute_leukemia_map/deconvolve.py             # composition.csv  (NNLS, production)
python3 acute_leukemia_map/add_stjude_tall.py        # append local St. Jude diagnosis T-ALL
python3 acute_leukemia_map/comp_vs_intrinsic.py      # comp_vs_intrinsic.json (Part 2)
python3 acute_leukemia_map/make_map.py               # skew_heatmap.png  (the 3-panel map)

# --- deconvolution benchmark (compared, not production) ---
python3 acute_leukemia_map/export_instaprism_merged.py && Rscript acute_leukemia_map/run_instaprism_update.R
python3 acute_leukemia_map/export_music_cordes.py      && Rscript acute_leukemia_map/run_music_plain.R
python3 acute_leukemia_map/compare_deconvolution_methods.py
python3 acute_leukemia_map/benchmark_deconvolution_methods.py

# --- Part 2 single-cell + flow-complement (AML) ---
python3 run_flow_complement.py                       # results/flow_complement.png
python3 run_sc_cellintrinsic.py                      # results/sc_cellintrinsic.png (genotype-defined)
```

## Layout

```
distill_writeup/     the write-up: index.html + client-side figure data (data/*.js)
acute_leukemia_map/  the map: references, deconvolve (NNLS, production), 3-tool benchmark
                     exports/R, comp_vs_intrinsic, make_map; composition.csv + skew_heatmap.png
  cordes_native_benchmark/
                     the merged-35 pipeline that builds every write-up figure;
                     theta_merged/ holds the vendored per-method compositions
src/                 annotations.py (ontology, source of truth), lesions.py (labels),
                     paths.py (where the un-versioned data lives), + utils
single_cell/         CloneTracer + scAtlas + GoT-Splice single-cell validation
data/                lesion_labels.csv; external/ (git-ignored data roots)
results/             AML cell-intrinsic figures (cell_intrinsic, sc_cellintrinsic, flow_complement)
archive/             superseded references + deconvolution runs, with a note on what replaced each
exploratory/         archived phase-1 WHO-classification work (the AML-MRC twist)
ANNOTATIONS.md       the controlled vocabulary
```

Data that is not in git: `RNA-seq/` and `external/` (raw counts and the Cordes object),
`data/external/` (machine-specific roots), and large regenerable intermediates. All are
re-derivable from the accessions cited above; see `.gitignore` for the exact rules.
