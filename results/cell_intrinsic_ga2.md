# Cell-intrinsic vs compositional, with the best deconvolution method

Repeat of the cell-intrinsic / composition analysis (`run_cell_intrinsic.py`) using
the **winning** GA2 deconvolution as the composition axis instead of the coarse
van-Galen 9-score composition.

- **Best method = InstaPrism** (see `acute_leukemia_map/cordes_native_benchmark/`
  benchmark: best on the matched no-thymic AML control, coarse r=0.878 / fine r=0.663).
- **Composition axis** = InstaPrism GA2 21 no-thymic cell-state fractions + flow blast%.
- Everything else identical to `run_cell_intrinsic.py` (same LOCO-by-cohort folds,
  same CMIM 2-bit expression panel). The `expr`-only AUCs are **bit-identical** to the
  van-Galen run, so this is a clean controlled swap of the composition block only.

Script: `run_cell_intrinsic_ga2.py`  ·  Outputs: `cell_intrinsic_ga2.{json,png}`,
`cell_intrinsic_ga2_compare.{csv,png}`.

## Result

The ranking is preserved but sharpened (Spearman ρ=0.61, p=1e-3 vs the van-Galen run):

- **Compositional** (mixture a good deconvolution already captures): RUNX1-RUNX1T1 (6%
  intrinsic), PML-RARA (8%), GATA2/MECOM (9%), CEBPA (10%), CBFB-MYH11 (27%), NPM1 (27%).
  Balanced / core-binding-factor fusions lock cells into a characteristic differentiation
  state — flow-style composition explains them.
- **Cell-intrinsic** (real expression program beyond the mixture): DEK-NUP214 (100%),
  U2AF1 (77%), NUP98 (70%), SF3B1 (58%), STAG2 (57%), KMT2A (46%). Poorly-differentiated
  fusions and spliceosome/cohesin mutations carry a within-state program. This matches the
  single-cell finding that splicing/epigenetic drivers lean intrinsic, fusions compositional.

## The methodological point (why the numbers move)

Switching to InstaPrism GA2 composition **lowered** the composition-only AUC for **18/24**
lesions, raising the mean cell-intrinsic fraction by +0.08 (15 up, 6 down, 3 unchanged).
A *better* composition estimate revealed *more* cell-intrinsic signal, not less — because
the van-Galen 9-score "composition" over-credited composition: it includes expression-program
scores (HLA I / HLA II) that are cell-**intrinsic**, not cell-type fractions. The constrained,
benchmark-winning GA2 deconvolution is a purer composition axis and correctly leaves those
programs on the expression side.

This is not merely a noisier predictor inflating the residual: for 6 lesions (SRSF2,
GATA2/MECOM, STAG2, complex, del13q, del12p) GA2 predicts composition **better** than
van-Galen, so it is a genuine composition axis.

## Caveat (unchanged from the project's standing verdict)

A purer composition axis mechanically shifts signal toward "intrinsic," and absolute
intrinsic fractions remain method-dependent (bulk-vs-single-cell absolute fractions do not
agree). What is robust is the **qualitative axis** — which lesions are compositional vs
intrinsic — and its ordering, both preserved here across two independent composition
definitions. The absolute percentages are a within-analysis contrast, not a calibrated
measurement.
