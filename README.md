# Disentangling differentiation state from subtype detectability in acute leukemia

## → Read the article: **[eonurk.github.io/acute-leukemia-map](https://eonurk.github.io/acute-leukemia-map/)**

[![Bulk RNA-seq averages a tumour's cells together. Some of a subtype's signal is explained by the mix of differentiation states the cells occupy; the rest is expression beyond that composition.](distill_writeup/figures/figure_premise.svg)](https://eonurk.github.io/acute-leukemia-map/)

A Distill-style write-up with interactive figures, every panel downloadable as the CSV it was drawn
from. Source in [`distill_writeup/`](distill_writeup/); it is what GitHub Pages serves, and everything
else in this repository exists to produce it.

Built for **Built with Claude: Life Sciences** (Cerebral Valley × Gladstone).

---

## What it is about

A bulk leukemia transcriptome reflects two things at once: the differentiation states the tumour
occupies, and gene regulation those states do not explain. This repository separates the two across
**1,714 AML, B-ALL and T-ALL bulk RNA-seq samples**.

1. **Which normal hematopoietic states does each sample resemble?** — deconvolve every AML *and* ALL
   bulk sample onto one 35-state single-cell reference, using a method chosen against matched
   single-cell data rather than visual plausibility.
2. **Is a subtype's signature just that composition?** — for each molecular subtype, test whether
   expression adds held-out information *after* the 35 state fractions are already in the model.

## The headline

Fusion- and aneuploidy-defined entities are detected from **composition alone**. Myelodysplasia-related
point mutations are not, and take most of their detectability from **expression**.

|  | median composition-only AUC | median expression share |
|---|---|---|
| AML entities (fusions, CEBPA) | 0.889 | 19% |
| B-ALL subtypes | 0.854 | 18% |
| MDR point mutations | 0.615 | 54% |

At the ends: CEBPA 2%, PML-RARA 5%, RUNX1-RUNX1T1 8% and CBFB-MYH11 13% expression share, each already
identified at held-out AUC 0.93–0.96 from the 35 fractions; STAG2 67%, SF3B1 64% and U2AF1 59% start near
chance under composition. The split is not explained by mechanism class — SRSF2, a splicing factor, sits
at 30%, nearer the compositional end than several cytogenetic subtypes.

---

## The four parts

### Part 1 — data and the normal-cell reference

**Bulk (n = 1,714).** 1,236 AML profiles (Severens et al., AMLmap, 5 cohorts) + 328 B/T-ALL (GSE227832,
Nordic ALLIUM) + 150 diagnosis T-ALL from St. Jude Cloud, one per subject. Assembled in gene-symbol space
by `acute_leukemia_map/bulk_matrix.py` so every method sees the same universe.

**Reference (35 states).** Deconvolution can only recognise the states it is given.
**BoneMarrowMap** (Zeng et al.) supplies 32 marrow states — stem/progenitor, myeloid, erythroid,
megakaryocytic, B-cell, mature T/NK — but stops before the thymus, where T-ALL arises. To it we add the
three earliest intrathymic stages (**ETP-T, DN-T, DP-T**) from the **Park human thymus atlas**, merged at
the level of cells rather than of published signatures. Without them, T-ALL has no thymic state to land on
and its weight is redistributed to whichever marrow states resemble it most.

**Subtypes (~30).** Molecular-lesion granularity, not lumped classes. AML = 10 tier-1 entities + 8 MDR
mutations (STAG2/BCOR/SRSF2/ASXL1/U2AF1/SF3B1/EZH2/ZRSR2) + 6 MDS cytogenetics; ALL = HeH, ETV6::RUNX1,
T-ALL, KMT2A-r, TCF3::PBX1, PAX5alt, BCR::ABL1, iAMP21, hypodiploidy. `src/lesions.py` →
`data/lesion_labels.csv`.

The 35 states and the five lesion tiers live in `src/annotations.py` (`CELL_STATE_ORDER`); see
[`ANNOTATIONS.md`](ANNOTATIONS.md). One vocabulary, one source of truth — don't reintroduce older coarse
vocabularies.

### Part 2 — choosing the deconvolution method

NNLS, MuSiC and InstaPrism, run on the same bulk matrix, reference cells, gene filters and 35-state
labels, produce visibly different compositions. Visual plausibility cannot pick between them, so we score
them against **16 Leucegene AML specimens that have both bulk and single-cell RNA-seq** (GSE241989), by
projecting each single cell onto the same 35 states and comparing the resulting census with the estimate
from the matched bulk.

| method | mean per-specimen *r*, 5 lineages | mean *r*, 32 non-thymic states |
|---|---|---|
| **InstaPrism** (BayesPrism fixed-point) | **0.855** | **0.541** |
| MuSiC | 0.704 | 0.438 |
| NNLS | 0.513 | 0.200 |

InstaPrism wins at both resolutions, with a paired-bootstrap advantage over MuSiC of +0.15 (95% interval
0.04–0.28) at lineage resolution. The fine-state advantage is **not** resolved by 16 samples, and we do not
claim it. Correlation alone would not have been enough: per-specimen slopes show NNLS inverting lineage
rankings and MuSiC compressing fractions toward the mean, which a mean correlation hides.

> **This benchmark selects a method; it does not validate the compositions.** The single-cell "truth" is
> itself a projection onto the same reference with the same marker genes, so both sides share their errors
> — the *ranking* is supported, the absolute correlations are inflated. The matched specimens are all AML,
> so nothing here speaks to B-ALL or T-ALL accuracy.

### Part 3 — the map of 1,714 samples

InstaPrism applied to every sample; summarized per molecular subtype (`figure_skew_heatmap_merged.py`).

- **Panel a — where does this subtype sit?** Absolute, within-row normalized resemblance. AML on the
  primitive-to-myeloid continuum (PML-RARA in the GMP/neutrophil region, the promyelocytic arrest of APL);
  B-ALL on Pro-B/Pre-B; T-ALL on the early thymic states.
- **Panel b — what distinguishes it from the others?** Each state z-scored across displayed rows, which
  suppresses shared background and exposes relative enrichment. A strong panel-b signal can arise from a
  modest absolute weight: it is a contrast, not a cell fraction.

The recovered biology (PML-RARA is promyelocytic, T-ALL is thymic) is a **compatibility check, not a
discovery**. What the map adds is the common coordinate system: a CBFB-MYH11 AML, an ETV6-RUNX1 B-ALL and
a TLX3 T-ALL read against the same 35 columns, and the finer within-background distinctions become visible.
Subtype means summarise wide distributions — PML-RARA's summed myeloid fraction is 0.53 ± 0.11, but NPM1 is
0.46 ± 0.22.

### Part 4 — composition versus expression beyond composition

Per subtype, two held-out models on the same samples:

- **composition only** — the 35 estimated state fractions;
- **composition + genes** — the same 35 fractions plus 15 subtype-specific genes (CMIM-selected inside each
  training fold; held-out samples never influence filtering, discretization or selection).

```
expression share = (AUC[comp+expr] − AUC[comp]) / (AUC[comp+expr] − 0.5)
```

0% means composition supplies nearly all above-chance detection; 100% means genes do. AML is evaluated
leave-one-cohort-out; ALL by five-fold CV. Code: `comp_vs_intrinsic_merged.py`.

**Read the ordering, not the percentages.** Each share divides one estimated AUC by another and carries no
uncertainty interval. The gap between fusion entities and the splicing/cohesin subtypes exceeds that
uncertainty; a few points between neighbouring subtypes does not, and no claim rests on one. A high share
also does not mean a subtype is well detected — EZH2 has a 52% share on a joint AUC of 0.561, which is
barely separation at all. Among the mutations only SRSF2 (0.939) and STAG2 (0.847) combine a large
expression contribution with a model that classifies well.

---

## Honest limits

- **The thymic negative control does not pass.** An AML sample should place no weight on ETP-T/DN-T/DP-T.
  InstaPrism gives the 1,058 annotated AML samples a mean of **16.0%** on those three states. This is bleed
  between the two atlases, not tumour biology. It is why the Part 2 benchmark is scored on non-thymic states,
  why panel b z-scores, and why T-ALL's thymic enrichment is read as a contrast between rows and never as an
  absolute fraction in one sample. It does not propagate into Part 4, where subtypes are compared against
  same-disease controls carrying the same bleed.
- **The expression share is a ratio whose denominator is composition performance.** A subtype composition
  cannot detect gets a high share even for a modest absolute gain: across interpretable subtypes the share
  correlates −0.74 with composition AUC (and +0.85 with the absolute gain, so it is not *only* the
  denominator). Both AUCs are printed alongside every share.
- **Four subtypes are excluded** — del(12p), del(13q), i(17q)/del(17p), T-ALL NOS — because adding genes made
  held-out prediction *worse*. They are flagged †, hidden by default, and kept out of every summary statistic.
- **Deconvolution output is resemblance to a normal state.** Not tumour purity, not a histological cell
  fraction, not a developmental timestamp.
- **Blast percentage does not explain the gain.** Adding clinical blast % to the AML composition model moved
  AUCs by a mean of 0.006 (composition) and 0.004 (joint) across 22 subtypes.

## Earlier AML-only arc (in the repo, not in the write-up)

The composition/expression split was first established AML-only against a coarser composition, and validated
at single-cell resolution. Those scripts remain (`run_sc_cellintrinsic.py`, `run_flow_complement.py`,
`single_cell/`, `results/`) but **no figure in the article depends on them**, and their numbers are not
comparable to the 35-state shares above.

- **CloneTracer** (Beneyto-Calabuig et al.; 62,394 genotyped cells): within a fixed cell type, genotype-defined
  leukemic status is detectable from expression — AUC 0.84 in blasts, 0.62 in monocytes, and **at chance in
  lymphoid bystanders** (NK 0.50, B 0.55), the negative control that rules out batch.
- Coverage is the limit: STAG2/NUP98 have no genotyped single cells, and BCOR/SRSF2 cross-donor tests fail a
  sex/batch control. Only NPM1 (clean) and SF3B1 (subtle) have usable per-cell genotype — the single-cell arm
  supports the *concept*, not every driver.

**What would settle Part 4:** genotype-resolved single cells, in which mutant and wild-type cells are compared
*within* a cell type; deconvolution scored against pseudobulk mixed at known proportions rather than against a
projected single-cell census; and a stronger external anchor on the composition axis.

---

## Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.13. The R steps (InstaPrism, MuSiC) are optional — see *Data layout*.

## Data layout

Raw data and the large single-cell objects are **not** in git. Every script resolves them through one module,
`src/paths.py`, which reads environment variables and falls back to `<repo>/data/external/`:

| variable | holds | default |
|---|---|---|
| `AML_DATA_ROOT` | base for all of the below | `data/external/` |
| `AML_BMM_WORK` | `bmm.h5ad` + per-method deconvolution runs | `$AML_DATA_ROOT/bmm` |
| `AML_SCATLAS` | `aml_scatlas.h5ad`, `ens2sym.parquet` | `$AML_DATA_ROOT/scatlas` |
| `AML_CLONETRACER` | CloneTracer genotyped cells | `$AML_DATA_ROOT/clonetracer` |
| `AML_RNASEQ` | bulk count matrices | `<repo>/RNA-seq` |

```bash
export AML_DATA_ROOT=/Volumes/scratch/aml     # or symlink data/external/* yourself
```

A missing input raises a `FileNotFoundError` naming the variable to set, rather than failing deep inside a
loader.

**Most of the write-up needs none of this.** The three per-method θ tables the figures consume are vendored in
`acute_leukemia_map/writeup_pipeline/theta_merged/` (~2 MB), and the fitted results are committed as JSON/CSV.
Ten of the twelve write-up scripts run on a clean clone with nothing but `requirements.txt`.

The two exceptions refit models on gene expression, so they need the bulk counts (`$AML_RNASEQ`) and, for the
Ensembl→symbol map, `$AML_SCATLAS`:

- `comp_vs_intrinsic_merged.py` → `comp_vs_intrinsic_merged.json` *(committed)*
- `story_completion_expression.py` → `story_residual_program_*.csv` *(committed)*

Skip both and the figures still build from the committed outputs. R (InstaPrism, MuSiC) is only needed to
regenerate `theta_merged/`.

## Reproduce

### The write-up (no external data, no R)

```bash
cd acute_leukemia_map/writeup_pipeline
python3 comp_vs_intrinsic_merged.py           # Part 4 model → comp_vs_intrinsic_merged.json
python3 figure_skew_heatmap_merged.py         # Part 3: the differentiation-state map
python3 figure_method_heatmap_merged.py       # Part 2: methods side by side
python3 figure_matched_percelltype_merged.py  # Part 2: matched-sample benchmark
python3 figure_matched_persample_coarse_merged.py
python3 figure_comp_vs_intrinsic_final_merged.py   # Part 4: composition vs expression
python3 figure_composition_fingerprint_merged.py
python3 story_completion_expression.py        # residual-program figure + tables
python3 story_completion_stats.py             # stability / uncertainty / pan-lineage
python3 figure_part4_summary.py

python3 export_figure_data.py                 # distill_writeup/data/{intrinsic,matched}.js
python3 export_persample_composition.py       # distill_writeup/data/persample.js
```

Then open `distill_writeup/index.html` — the same page GitHub Pages serves, rebuilt from your outputs.
The interactive figures render client-side from
`distill_writeup/data/*.js`; the PNG/PDF under `distill_writeup/figures/` are the static equivalents, drawn by
the same scripts from the same inputs. Every figure offers its own numbers as CSV, assembled in the browser
from the arrays the canvas reads, so a download cannot disagree with the panel above it.

### Full pipeline (needs the data roots above)

```bash
python3 src/lesions.py                              # data/lesion_labels.csv

# --- reference + composition ---
python3 acute_leukemia_map/build_fine_reference.py   # reference_bmm_fine.npz  (32 marrow states)
python3 acute_leukemia_map/build_merged_reference.py # reference_merged_fine.npz (+ 3 thymic states)
python3 acute_leukemia_map/add_stjude_tall.py        # append local St. Jude diagnosis T-ALL

# --- the three methods (InstaPrism is the one the article uses) ---
python3 acute_leukemia_map/export_instaprism_merged.py && Rscript acute_leukemia_map/run_instaprism_update.R
python3 acute_leukemia_map/export_music_cordes.py      && Rscript acute_leukemia_map/run_music_plain.R
python3 acute_leukemia_map/deconvolve.py               # NNLS baseline
python3 acute_leukemia_map/benchmark_deconvolution_methods.py

# --- earlier AML-only single-cell arc (not used by the write-up) ---
python3 run_flow_complement.py                       # results/flow_complement.png
python3 run_sc_cellintrinsic.py                      # results/sc_cellintrinsic.png
```

## Layout

```
distill_writeup/     the article: index.html + client-side figure data (data/*.js), lib/figlib.js
                     figures/ holds the archival matplotlib versions
acute_leukemia_map/  references, the three deconvolution methods, exports/R
  writeup_pipeline/  the merged-35 pipeline behind every article figure; merged35.py is the shared
                     config, theta_merged/ the vendored per-method compositions
src/                 annotations.py (ontology, source of truth), lesions.py (labels),
                     paths.py (where the un-versioned data lives), natfig.py (palette), + utils
single_cell/         CloneTracer + scAtlas + GoT-Splice single-cell validation (earlier arc)
data/                lesion_labels.csv; external/ (git-ignored data roots)
results/             AML cell-intrinsic figures from the earlier arc
archive/             superseded references + deconvolution runs, with a note on what replaced each
exploratory/         archived phase-1 WHO-classification work (the AML-MRC twist)
ANNOTATIONS.md       the controlled vocabulary
```

Data not in git: `RNA-seq/` and `external/` (raw counts and the single-cell objects), `data/external/`
(machine-specific roots), and large regenerable intermediates. All are re-derivable from the accessions cited
in the write-up; see `.gitignore` for the exact rules.
