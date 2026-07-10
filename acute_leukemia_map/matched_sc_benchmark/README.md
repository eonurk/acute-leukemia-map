# Matched bulk ↔ single-cell deconvolution benchmark

The first **non-circular, matched-composition** test of the three deconvolution methods on
this cohort. Instead of scoring a method against the same marker-reconstruction it optimises
(the proxy benchmark in `../deconv_method_comparison/`, which is near-tautological for NNLS),
we compare each method's bulk composition to the composition **measured directly in single
cells from the same patient**.

## Data — 16 real-paired Leucegene specimens

Leucegene single-cell (10x 3′, GSE241989, Lavallée et al. *Cell Reports* 2024) deposits 17
primary AML specimens as processed matrices; 16 of them are also in our AMLmap bulk
(`study == LEUCEGENE_AML`), matched by native BCLQ id (`X02H066` bulk ↔ `02H066` sc). The
two pooled/multiplexed specimens (`02H017`, `03H112`) were not deposited demuxed, and
`17H065` has sc but no bulk — hence 16, not 20. Subtypes: KMT2A-r ×4, NPM1 ×4, NUP98, del(5q),
−7 ×2, complex ×3, plus one inconclusive; flow blast% 30–96.

## Pipeline

```bash
bash download_scrna.sh          # 16 specimens' 10x matrices from GEO → scrna/ (~810 MB, gitignored)
python3 sc_composition.py       # sc_composition.csv — per-cell typing → per-specimen census (TRUTH)
python3 benchmark_matched.py    # score NNLS / InstaPrism / MuSiC vs the census → *.csv + .png
```

`sc_composition.py` types every cell against the **same** 35-state reference
(`../reference_cordes_fine.npz`) and the **same** specificity markers as `../deconvolve.py`
(Pearson-nearest state, argmax). Using one reference for both sides removes the reference as a
confounder: a malignant blast is projected onto its nearest normal state exactly as the bulk
NNLS projects it, so truth and prediction live in the same coordinates. The sc census is thus
a per-cell **projection**, not an immunophenotype — the benchmark measures whether inverting
the bulk mixture recovers what you see cell-by-cell. The script also writes
`sc_cell_assignments.csv.gz`, so the per-cell Cordes/BMM projected labels can be inspected
directly.

## Result

Primary AML score excludes thymic development states (`ETP-T`, `DN-T`, `DP-T`), which are
impossible in AML marrow/PB and mainly measure thymus-reference bleed. Mean agreement vs the
single-cell census (n=16), Lin's CCC:

| method | fine CCC, no thymic | fine Pearson | fine RMSE | coarse lineage CCC, no thymic |
|---|---|---|---|---|
| **InstaPrism / BayesPrism** | **0.60** | **0.62** | **0.055** | **0.84** |
| NNLS | 0.23 | 0.24 | 0.094 | 0.69 |
| MuSiC | 0.22 | 0.24 | 0.095 | 0.43 |

All-35 scores are still written, but they are secondary for AML because they include thymic
states that should not exist in these specimens. Coarse lineage groups are
`primitive`, `myeloid`, `ery/mega`, `B`, and `T/NK`.

**This inverts the proxy benchmark**, where NNLS "won" the marker-reconstruction it alone
minimises. Against measured composition, the Bayesian mixture (InstaPrism) recovers the actual
cellular makeup best; corrected plain MuSiC and NNLS are similar by CCC, with different state
biases. This is exactly why the matched sc benchmark matters: identity projection and mixture
fraction recovery are not the same endpoint.

Two mechanistic findings behind the numbers:

- **NNLS collapses the progenitor spread.** The census spreads blasts across the myeloid
  ladder (LMPP 14%, GMP-Mono 9.6%, cDC 9.5%, GMP 8.0%, MLP 7.3%, Cycling-Prog 6.3%);
  NNLS's sparse
  corner solution zeros LMPP/GMP/Cycling-Prog and over-commits to GMP-Neut (19% vs 3% truth)
  and HSC (17% vs 0.4%). Crisp but wrong-in-detail.
- **InstaPrism carries the thymic batch bleed.** It puts ~33% of its mass in DP-T/ETP-T/DN-T —
  thymic T-development states that cannot exist in AML marrow/PB (the second-dataset artifact
  the map's panel-B z-score removes). Excluding those impossible states is the fair comparison
  and lifts InstaPrism to CCC 0.60; NNLS is unaffected (it barely uses them).

## Caveats

- **sc "truth" is a projection** on the same reference (see above), so absolute CCC is modest
  by construction — the **ranking** is the robust output, not the absolute values.
- **scRNA prep not verified.** GEO lists only "10x 3′, multiplexed"; the surfaceome paper's
  focus on primitive/LSC cells raises the possibility of CD34/blast enrichment. If enriched,
  the census under-represents lymphoid/mature cells — which is the most likely reason the bulk
  methods' lymphoid fraction (0.2–0.5) far exceeds the census (<0.1) and the **flow anchor**
  (corr of lymphoid fraction with 100−blast%) is the weakest leg. Confirm against the Cell
  Reports methods before reading the lymphoid/mature comparison as bulk error.
- **n=16, Leucegene-only, adverse-enriched** (KMT2A/complex/−7/del5q). A projection census also
  inherits droplet granulocyte dropout. Treat as a strong internal check, not a universal LoD.

Outputs: `sc_cell_assignments.csv.gz`, `sc_composition.csv`, `sc_qc.csv`,
`benchmark_matched_{persample,perstate,summary,summary_nothymic,primary_summary}.csv`,
`benchmark_matched_coarse_{persample,summary,summary_nothymic,primary_summary}.csv`,
`benchmark_matched.png`, `benchmark_matched_coarse.png`.
