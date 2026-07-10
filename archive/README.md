# Archive — superseded code and artifacts

Nothing here is on the path that builds the write-up. These files are kept because
they document *why* the production choices look the way they do; a reviewer asking
"did you try the obvious thing?" should find the answer here rather than in git
history alone.

Everything was moved with `git mv`, so `git log --follow <file>` still works.

## `superseded_references/`

The reference atlas went through three generations. Only the third is used.

| file | superseded by | why |
|---|---|---|
| `build_reference.py` | `acute_leukemia_map/build_fine_reference.py` | coarse 14-type atlas; too lumped to separate GMP-Neut from GMP-Mono, so APL and monocytic AML collapsed onto the same state |
| `build_cordes_reference.py` | `acute_leukemia_map/build_merged_reference.py` | early thymus-only reference, before BM+thymus were merged into one 35-state space |
| `reference_merged.npz` | `reference_merged_fine.npz` | coarse-state build of the merged reference |
| `reference_integrated_fine_alpha025.npz` | `reference_merged_fine.npz` | anchor-integration variant (alpha=0.25); integration bled malignant signal into normal states |
| `composition_*.csv` (5 files) | `acute_leukemia_map/composition.csv` | intermediate deconvolution runs against the references above |
| `landscape.png` | `acute_leukemia_map/skew_heatmap.png` | first-pass figure, replaced by the three-panel map |

## `superseded_deconvolution/`

Export/run pairs for reference generations that are no longer built. The live pairs
are `export_instaprism_merged.py` + `run_instaprism_update.R` and
`export_music_cordes.py` + `run_music_plain.R`.

| file | superseded by | why |
|---|---|---|
| `export_instaprism.py`, `run_instaprism.R` | `export_instaprism_merged.py`, `run_instaprism_update.R` | targeted the BMM-only reference |
| `export_instaprism_projected.py` | `export_instaprism_merged.py` | projected-label variant; the projection step is now inside the merged reference build |
| `run_instaprism_update_matched.R` | `run_instaprism_update.R` | one-off run restricted to the 16 matched Leucegene samples |
| `export_music.py`, `run_music.R` | `export_music_cordes.py`, `run_music_plain.R` | tree-guided MuSiC; this was the misleading run described in README.md — `music_prop(..., normalize=FALSE)` on marker-restricted inputs is the correct path |
| `run_music_allgenes.R`, `run_music_allgenes_matched.R` | `run_music_plain.R` | all-genes MuSiC; kept because the marker-restriction choice is a reviewable methods decision |

## Related

`exploratory/phase1_who_classification/` holds the earlier WHO-classification arc
(gene-panel selection, the AML-MRC result) that preceded the differentiation map.
