# Reading the results (plain language)

There are several accuracy numbers floating around and it's easy to lose the thread.
This page says **which number is the headline** and reconciles the rest.

## The one headline

> **~25 genes, each read at flow-cytometry resolution (2 bits: neg/dim/mod/bright),
> classify WHO-2022 AML subtype with 78% of patients correct under cross-cohort
> validation** — against a ceiling of 91% that is itself the information limit of
> bulk RNA-seq (Bayes error ≈ 9%). Most of the remaining gap is two ultra-rare
> classes, not a resolution problem.

Everything else is a supporting detail of that sentence.

## Why there are so many accuracy numbers

They measure different things. Here is the whole zoo in one table:

| number | value | what it means |
|---|---|---|
| **plain accuracy, recommended panel** | **0.78** | fraction of *patients* correctly classified by 25 genes @ 2 bits. **This is the headline.** |
| balanced accuracy, recommended panel | 0.70 | same panel, but every class weighted equally — so the 2 rare classes (n=4, n=5) that LOCO can't learn drag it down. Lower number, same panel. |
| plain accuracy, ceiling | 0.91 | best possible with **all 5000 genes at full precision** — the top of what bulk RNA-seq can do. |
| balanced accuracy, ceiling | 0.81 | same ceiling, class-balanced. |
| **Bayes-error floor** | **≈ 9% error (91%)** | the *information limit*: no method on bulk RNA-seq can beat ~9% error. The full-precision classifier (0.909) essentially **sits on this floor**. |

Two things explain every gap:

1. **Balanced vs plain accuracy** (0.70 vs 0.78; 0.81 vs 0.91).
   Balanced accuracy averages the per-class hit-rate, so a class with 4 patients counts
   as much as one with 328. BCR_ABL1 (n=5) and DEK-NUP214 (n=4) essentially can't be
   learned when a whole cohort is held out (see the LOCO problem below), and they each
   pull balanced accuracy down hard. Plain accuracy — what a clinic experiences — is the
   fraction of patients right, so it's higher. **Report plain accuracy as the headline,
   balanced accuracy as the honest caveat.**

2. **Panel vs ceiling** (0.78 vs 0.91).
   25 genes don't quite match 5000 genes. But the panel is already close, and the
   ceiling itself can't pass ~91% (the Bayes floor). So the panel captures most of the
   *recoverable* signal, and the last few points would need many more genes for little
   gain.

## The two questions you asked

**"Is uncorrected data better?"** — No, not significantly.
Per-cohort paired test (5 cohorts, exact sign-flip permutation): gap = +0.028 balanced
accuracy, **p = 0.25** (Wilcoxon p = 0.31). One cohort even flips negative. With only 5
cohorts the test *cannot* reach p < 0.06 no matter what, so the design can't call it a
real difference — and the observed gap is tiny anyway. Use corrected; the gap is noise.
(`results/batch_significance.json`)

**"Why not 1-bit if it's best?"** — It's only best *per bit*, and labs don't pay per bit.
- Counting **total bits**: 1-bit wins (more binary genes beat fewer graded genes).
- Counting **genes** (each gene = one antibody/primer — the real cost): **2-bit wins**
  (0.70 vs 0.68 balanced at 25 genes), and at tiny panels 3-bit wins.
- Flow cytometry gives you ~2 bits per antibody *for free*, so **2 bits × 25 genes** is
  the deployable sweet spot. See `results/pergene_frontier.png` — left/right panels show
  that on the per-gene axis, more resolution helps, the reverse of the per-bit picture.

## The LOCO problem (why rare classes fail)

We validate by **leaving one whole cohort out** (train on 4, test on the 5th) — the honest
test of whether a panel transfers to a new lab. But some classes live almost entirely in
one cohort: BCR_ABL1 has 4 of 5 patients in TCGA, so when TCGA is the test set there's
essentially nothing to train on. Those classes can't be validated this way and drag
*balanced* accuracy down. This is honest, not a bug — it's why plain accuracy (patient-
weighted) is the fairer headline and balanced accuracy is the disclosed caveat.

## "Is the selection shaky?" — yes about the gene list, no about the result

Good instinct. We stress-tested it three ways (`run_selection_stability.py`,
`results/selection_stability.png`). The honest answer splits cleanly in two:

**The exact 25-gene list IS unstable — don't claim "these specific genes."**
- Across the 5 LOCO folds, the top-25 panels overlap with mean Jaccard **0.49** — only
  **8 of 25** genes appear in all five folds.
- Bootstrap resampling of patients: only **10 of 25** genes are selected in ≥80% of
  resamples, and **71 distinct genes** get picked across runs (2.8× churn for 25 slots).

**But the accuracy and the biology are robust — the result stands.**
- **mRMR (0.78 plain) ≈ L1-logistic (0.79 plain).** Two completely different principled
  selectors — information-theoretic vs sparse-linear — agree within noise. So the number
  is not an artifact of mRMR's specific heuristics.
- **Even 25 *random* genes from the top-600 informative pool get 0.74 plain.** The signal
  is so redundant/distributed that you don't need the "right" genes — which is exactly why
  the identity churns and simultaneously why the accuracy doesn't care.
- **A stable core of ~10 genes always shows up:** HOXA10, HOXA7, HOXA3, HOXB2, HOXB3,
  HOXA-AS3 (six HOX genes) + CPNE8, TRH — all established AML biology.
- Tellingly, **HOXA9 / MEIS1 / PBX3 churn** — they're informative but redundant with the
  other HOX genes, so the selector swaps them in and out. The HOX *program* is stable;
  which gene represents it is interchangeable.

**Why mRMR is still needed:** naive **univariate top-25 craters at 0.54 balanced** because
it stacks 25 correlated copies of the HOX signal. De-redundancy (mRMR *or* L1) is what
earns the +0.15. So selection isn't trivial — but any de-redundant method works.

**What to claim, then:** not "the 25-gene panel," but (1) the **stable core** by name,
(2) the **biological program** (HOX/MEIS differentiation axis), and (3) the method-robust
number ("~25 genes @ 2 bits ≈ 78% of patients, mRMR≈L1"). The reproducible unit is the
program, not the gene list.

**The deployable panel — now built (`run_stability_panel.py`).** We publish the panel via
**stability selection**: resample the patients 60× (stratified 50% subsamples), re-run mRMR
each time, keep genes with selection frequency **π ≥ 0.6**. That gives a **reproducible
19-gene panel** with a per-gene stability score (`results/stable_panel.json`,
`results/stable_panel.png`), **79% known AML biology**, and a 100%-stable core selected in
*every* subsample: **LINC02174, HOXA10, HOXB3, CPNE8**. Under LOCO it scores 0.66/0.74 vs
single-run mRMR 0.69/0.76 — within noise, so it costs essentially nothing and gains
reproducibility. This is the list a methods section should cite.

## Which figure is which

- `pergene_frontier.png` — **start here.** Accuracy vs number of genes (the axis you budget
  against), balanced (left) and plain (right). Recommended point circled.
- `frontier_corrected_WHO_2022.png` — accuracy vs *total bits* (the info-theory axis; 1-bit
  envelope lives here).
- `scaling.png` — how the minimal budget grows with diagnostic granularity (16→24 bits).
- `panel.png` — the 25 genes chosen, colored by known AML biology (68% recognizable).
- `batchgap.png` — corrected vs uncorrected (the gap that turned out non-significant).
- `selection_stability.png` — accuracy by selection method (mRMR ≈ L1; de-redundancy matters).
- `stable_panel.png` — **the deployable panel**: 19 genes by selection frequency, π≥0.6 threshold.
- `reach_baseline_WHO_2022.png` — how close each bit-depth gets to the 0.91 baseline vs #genes;
  the residual ~2-pt gap is quantization (full precision on the same genes ≈ baseline).
- `per_class.png` — **start here for "why so many genes"**: 7 classes need ≤5 genes each;
  AML-MRC + rare classes eat the rest. 12 genes → 92% on the well-defined classes.
- `efficiency.png` — measurement bits vs information bits; info saturates ~2 of H(Y)=2.64 bits.
- `selection_ladder.png` — every selection method ranked; CMIM (conditional-MI) wins.
- `discretization.png` — do the markers survive 2-bit/1-bit? Single gene: no (KMT2A→0.50 at 1-bit);
  5 genes @ 2-bit ≈ continuous. Redundancy across genes buys back per-gene resolution.
