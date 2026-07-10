# Cordes-Native Benchmark — and the write-up's figure pipeline

Two things live here, and the directory name only names the first.

1. **The integration-control benchmark.** It avoids splicing BMM expression states
   to Cordes thymus states. Instead it uses the Cordes integrated BM+thymus object's
   own `Global Annotations 2` labels for cell identity, then computes expression
   signatures from raw RNA counts.
2. **Every figure in `distill_writeup/`.** The `figure_*_merged.py`, `story_completion_*.py`
   and `export_*.py` scripts here build the write-up. `merged35.py` is their shared
   config. See the "Reproduce → the write-up" section of the top-level `README.md`;
   that path needs no external data.

## Pipeline (the benchmark)

Needs the data roots from `src/paths.py`. `$BMM_WORK` below is whatever
`AML_BMM_WORK` resolves to (default `data/external/bmm`).

```bash
python3 build_cordes_native_reference.py
python3 deconvolve_cordes_native_nnls.py
python3 sc_project_cordes_native.py
python3 benchmark_cordes_native.py
python3 export_cordes_native_methods.py

GA2="${AML_BMM_WORK:-$PWD/../../data/external/bmm}/cordes_native_ga2"
MUSIC_WD="$GA2/music"          Rscript ../run_music_plain.R
INSTAPRISM_WD="$GA2/instaprism" Rscript ../run_instaprism_initial.R

python3 compare_cordes_native_methods.py
```

## Outputs

- `reference_cordes_native.npz`: raw-count pseudobulk signatures for 27 Cordes-native states.
- `cordes_native_nnls_composition.csv`: all 1,714 bulk samples deconvolved by NNLS.
- `sc_cell_assignments_cordes_native.csv.gz`: Leucegene single-cell projected Cordes labels.
- `sc_composition_cordes_native.csv`: matched Leucegene per-sample projected composition.
- `benchmark_cordes_native_nnls_summary.csv`: matched bulk-vs-sc benchmark.
- `benchmark_cordes_native_nnls.png`: fine and coarse no-thymic diagnostic scatter.
- `method_comparison/`: NNLS, MuSiC, and initial InstaPrism deconvolution tables and
  aberration heatmap on the same 27-state `Global Annotations 2` ontology.

## Current Matched Result

NNLS bulk fractions vs matched Leucegene scRNA projected onto Cordes-native states:

| scope | Pearson | CCC | RMSE |
|---|---:|---:|---:|
| fine no-thymic | 0.565 | 0.529 | 0.115 |
| fine all Cordes states | 0.460 | 0.432 | 0.102 |
| coarse no-thymic | 0.854 | 0.840 | 0.112 |
| coarse all Cordes states | 0.634 | 0.582 | 0.201 |

The no-thymic scores are the primary AML control because thymic development
states should not exist in AML marrow/PB specimens.

## Best Method (all three scored on the matched set)

`benchmark_cordes_native_allmethods.py` scores NNLS, MuSiC, and InstaPrism against
the same 16 matched Leucegene samples (NNLS numbers reproduce exactly). On the
primary AML control (no-thymic), **InstaPrism wins** on every metric:

| method | coarse no-thymic r | fine no-thymic r | coarse RMSE | fine JSD |
|---|---:|---:|---:|---:|
| **InstaPrism** | **0.878** | **0.663** | **0.101** | **0.186** |
| NNLS | 0.854 | 0.565 | 0.112 | 0.237 |
| MuSiC | 0.706 | 0.412 | 0.156 | 0.300 |

Mean no-thymic Pearson (coarse+fine): InstaPrism 0.770 > NNLS 0.709 > MuSiC 0.559.
Outputs: `benchmark_cordes_native_allmethods.csv`, `benchmark_cordes_native_allmethods.png`.
InstaPrism's GA2 composition is what the repeated cell-intrinsic analysis uses
(`../run_cell_intrinsic_ga2.py`).

## Full Method Comparison

The GA2 method comparison now uses the same Cordes-native raw-count cells and
states for NNLS, MuSiC, and initial InstaPrism:

- `method_comparison/nnls_composition.csv`
- `method_comparison/music_composition.csv`
- `method_comparison/bayesprism_composition.csv`
- `method_comparison/cordes_native_ga2_method_heatmap.png`

Mean broad lineage mass by sample group:

| method | group | primitive | myeloid | erythroid | B | T/NK |
|---|---|---:|---:|---:|---:|---:|
| NNLS | AML | 0.396 | 0.267 | 0.053 | 0.006 | 0.278 |
| NNLS | B-ALL | 0.126 | 0.033 | 0.084 | 0.249 | 0.508 |
| NNLS | T-ALL | 0.177 | 0.048 | 0.124 | 0.024 | 0.627 |
| MuSiC | AML | 0.558 | 0.277 | 0.019 | 0.045 | 0.102 |
| MuSiC | B-ALL | 0.287 | 0.033 | 0.039 | 0.430 | 0.211 |
| MuSiC | T-ALL | 0.178 | 0.154 | 0.050 | 0.049 | 0.570 |
| InstaPrism | AML | 0.287 | 0.284 | 0.033 | 0.013 | 0.383 |
| InstaPrism | B-ALL | 0.224 | 0.053 | 0.033 | 0.277 | 0.414 |
| InstaPrism | T-ALL | 0.170 | 0.059 | 0.050 | 0.031 | 0.690 |
