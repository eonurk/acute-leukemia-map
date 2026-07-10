# How many bits to diagnose a leukemia?

An information-efficiency lens on molecular AML classification, built on the
Severens et al. AMLmap cohort (n = 1,224 bulk RNA-seq AML samples, 5 cohorts).

Question: given a fixed measurement budget `total bits = (#genes) × (bits/gene)`,
how should it be spent to recover the WHO-2022 genetic class — and how does the
minimal budget grow as the diagnostic distinction gets finer?

> **Confused by the numbers? Read [RESULTS_EXPLAINED.md](RESULTS_EXPLAINED.md) first** —
> it says which single number is the headline (78% of patients correct with 25 genes
> @ 2 bits) and reconciles balanced vs plain accuracy, panel vs ceiling, and the
> per-bit vs per-gene views in plain language.

## What was actually built (this session)

A complete, honest, LOCO-validated pipeline that runs end-to-end on CPU in ~1 min:

| module | role |
|---|---|
| `src/data.py` | load corrected/uncorrected counts, align metadata, drop non-diagnostic labels, LOCO groups, coarse label |
| `src/quantize.py` | per-gene quantile binning to `2^b` levels, **fit on train only** |
| `src/featsel.py` | vectorized discrete `I(gene_b; Y)` over all 41,862 genes + mRMR greedy ordering |
| `src/infometrics.py` | `H(Y)`, confusion-matrix MI, **Cover–Hart Bayes bracket** (not a Fano floor — see below) |
| `src/validate.py` | leave-one-cohort-out splits + one-hot logistic panel classifier |
| `run_frontier.py` | accuracy vs total bits, per resolution `b∈{1,2,3,4}` |
| `run_batchgap.py` | corrected vs uncorrected on shared genes = batch leakage |
| `run_scaling.py` | bits-needed vs `H(Y)` across granularities |
| `select_panel.py` / `annotate_panel.py` | information-optimal panel + marker annotation |

## Headline results

**0. The difficulty is one category, not 11 classes** (`run_per_class.py`, `results/per_class.png`).
Per-class one-vs-rest: 6–7 well-defined classes are detected at ≥0.95 AUC with **1–3 genes
each** (RUNX1-RUNX1T1 needs a *single* gene, AUC 0.996). The gene budget is consumed almost
entirely by **AML-MRC** (n=328) — but NOT because it is undiscoverable. WHO-2022 defines
AML-MR by 8 myelodysplasia-related gene mutations (ASXL1/BCOR/EZH2/SF3B1/SRSF2/STAG2/U2AF1/ZRSR2,
all present in `aberrations_oh.csv`) plus MDS-related cytogenetics. Split AML-MRC by these
*defining lesions* and most are individually detectable from expression (`run` below,
`results/mrc_lesions.png`): **SRSF2 AUC 0.97, SF3B1 0.93, ZRSR2 0.92 — rivaling the fusions** —
del(5q) 0.88 and −7/del(7q) 0.84 via gene dosage; only the chromatin mutations (ASXL1/BCOR/EZH2
~0.70–0.77) are genuinely subtle. So "AML-MRC needs >34 genes" is a *labelling* artifact: it is
~10 molecular entities merged into one class, and detecting the union needs one detector per
lesion. The honest fix is to classify at molecular-lesion granularity, not the WHO blob.
(NUP98 and the rare classes — BCR_ABL1 n=5, 1-gene AUC 0.26, below random — remain unlearnable
here for lack of samples.) On the **seven
transcriptionally-defined classes, ~12 genes @ 2 bits give 0.92 plain / 0.93 balanced accuracy**,
with balanced ≈ plain (the rare-class drag gone). This is the honest headline: the intuition
"a handful of genes per class" is correct; the apparent gene-hunger of the full 11-class problem
was one heterogeneous residual category contaminating every aggregate number.

**And it needs no batch correction.** On RAW uncorrected counts, leave-one-cohort-out (a truly
blind test — unlike the ComBat matrix, which was corrected jointly over all cohorts and so leaked
the held-out cohort into preprocessing), the same panel scores **0.94 plain / 0.93 balanced at
12–15 genes — better than corrected**. The fusion-driven markers have effect sizes that dwarf
batch, so they transfer across labs natively; ComBat, by removing cohort-correlated variance,
was quietly erasing real subtype signal. This is the deployment-grade result: you can't
batch-correct a single incoming patient, and you don't need to.


**1. The frontier has a sharp knee, and the best resolution depends on the cost model.**
`results/frontier_corrected_WHO_2022.png`. ~12–18 total bits already reaches the plateau.
Which resolution is "best" depends on what you count:
- **Per bit** (equal total-bit budget): **1 bit/gene is the efficient envelope** —
  spreading a fixed budget over more binary genes wins. This is the info-theory answer.
- **Per gene** (equal gene count — the real assay constraint, since each gene = one
  antibody/primer): **2 bit/gene wins** (0.702 vs 0.681 at 25 genes), and at very small
  panels 3-bit wins. The fewer genes you can afford, the more bits each should get.

**Deployment recommendation: ~2 bits × 25–35 genes.** Real assays are gene-limited,
not bit-limited, and flow cytometry gives ~2 bits (neg/dim/mod/bright) per antibody for
free. The `genes × bits` single budget is a useful abstraction but prices a gene and a
bit as interchangeable, which is false in the lab.

**2. A valid Bayes-error bracket (the Fano step in the original plan is wrong).**
Fano from a confusion matrix does **not** yield a Bayes-error floor: DPI gives a
*lower* bound on `I(X;Y)`, whereas a floor needs an *upper* bound. We instead
report a genuine sandwich, estimated in-distribution (LOCO inflates 1-NN error via
batch shift and breaks the bracket):

> **Bayes error for WHO-2022 from bulk RNA-seq ≈ 8.4 – 9.1%.**
> The full-precision classifier (err ≈ 9.1%) essentially *achieves* the Cover–Hart
> floor — bulk RNA-seq is near-Bayes-optimal for this label, and no panel can beat ~9%.

`I(Ŷ;Y) ≈ 1.67 of 2.64 bits` is reported separately, only as its honest meaning:
a DPI lower bound on the diagnostic information present.

**3. Measurement bits scale sub-linearly with diagnostic granularity.**
`H(Y)` doubles (1.94 → 3.98 bits) but bits-needed grows only 16 → 24. Finer
diagnoses are cheap because they reuse shared transcriptional structure;
`results/scaling.png`. (Coarse and WHO are defensible; the 17-cluster point is
flagged circular — the label is expression-derived.)

**4. The panel rediscovers AML biology — as a *program*, not a fixed gene list.**
The top-25 panel (`results/panel.png`) is **68% established AML biology** with zero
priors: dominated by the HOX cluster (HOXA10/A7/A3/A9, HOXA-AS3, HOXB2/B3/B4/B5) plus
MEIS1, PBX3, MN1, BAALC-AS2. The HOX/MEIS1 differentiation axis is exactly what separates
NPM1/KMT2A from core-binding-factor AML.

Stress-tested for stability (`run_selection_stability.py`, `results/selection_stability.png`):
the **exact gene list is not reproducible** (cross-fold Jaccard 0.49; 2.8× bootstrap churn),
but the **result is robust** — mRMR (0.78 plain) ≈ L1-logistic (0.79), and even random genes
from the informative pool reach 0.74. Naive univariate selection craters (0.54 balanced), so
**de-redundancy is essential** but any de-redundant method works.

**The deployable panel is therefore produced by stability selection**, not one greedy run
(`run_stability_panel.py`, `results/stable_panel.png`): Meinshausen–Bühlmann complementary
subsampling (60 stratified 50% subsamples), keep genes with selection frequency **π ≥ 0.6**.
This yields a **reproducible 19-gene panel** with a per-gene stability score, **79% known AML
biology** (9 HOX-axis + 6 markers), and a 100%-stable core of **LINC02174, HOXA10, HOXB3,
CPNE8**. Honest cost: under LOCO it scores 0.66/0.74 (balanced/plain) vs single-run mRMR
0.69/0.76 — within noise, so stability selection buys reproducibility at no meaningful
accuracy cost. `results/stable_panel.json` is the list you would put in a methods section.

**5. Batch leakage is negligible under LOCO — the corrected/uncorrected gap is within noise.**
Corrected vs uncorrected (shared 41,862 genes) differ by mean +0.025 balanced accuracy,
but the typical LOCO fold std is 0.081 — the gap is ~0.3× the noise, and ceilings are
identical (0.806 vs 0.804). We can't statistically distinguish them (`results/batchgap.png`).
The small lean is in the batch-leakage direction (uncorrected ≥ corrected), but is partly
real signal that ComBat over-removed (cohort correlates with class here). A per-cohort
paired **exact sign-flip permutation test gives p = 0.25** (Wilcoxon p = 0.31) — not
significant; one cohort even flips negative, and with 5 cohorts the test cannot reach
p<0.06 regardless (`run_batch_significance.py`). **We report corrected as the defensible
headline** (it's what transfers to a new lab), but the finding is that LOCO already did
the work batch correction was meant to do. The proposal's batch worry is real only under
random k-fold.

## Corrections applied vs the original proposal

- **Non-diagnostic labels dropped.** `Inconclusive` / `AML, no RGA found` /
  `AML, rare RGA` (154 samples) are absence-of-lesion buckets, not diagnoses.
  Target = 11 real classes over 1,070 samples.
- **Fano floor replaced** by the Cover–Hart bracket + DPI-honest `I(Ŷ;Y)`.
- **AMLmapR is not a WHO baseline** — it is an SVM over the 17 *clusters*. There is
  no published transcriptome→WHO minimal-panel baseline; this is fresh.
- **Rare classes cannot be LOCO-validated** (e.g. BCR_ABL1 has 4/5 members in one
  cohort). They drag balanced accuracy honestly; plain accuracy is higher.
- **Leakage hygiene:** quantile edges + selection + variance ranking all fit inside
  the training fold; corrected/uncorrected compared on shared genes only.

## Not built (deliberately deferred)

The single-cell cell-intrinsic-vs-compositional extension. At n = 16/19 patients the
within-cell-type conditional-MI curve inherits the same estimator problems amplified,
and the data wasn't in hand. It's framed as future work, not a headline.

## Run it

```bash
python3 run_frontier.py corrected WHO_2022   # Figure 1 + Bayes bracket
python3 run_batchgap.py                      # Figure: batch leakage
python3 run_scaling.py                       # Figure 2: bits vs H(Y)
python3 select_panel.py && python3 annotate_panel.py   # Figure 4: panel
python3 make_figures.py corrected_WHO_2022   # re-render frontier
```
