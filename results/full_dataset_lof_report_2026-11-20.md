# Full-Dataset Embedding Anomaly Detection — Complete Results

**Date:** 2026-11-20
**Sample:** All 61,578 galaxy images in the Galaxy Zoo 2 / "Galaxy Zoo – The Galaxy Challenge" training set (no sampling or filtering).
**Models:** Zoobot (astronomy-specific embeddings), CLIP (general-purpose, text-supervised), DINOv2 (general-purpose, self-supervised).
**Compute:** Kaggle GPU (T4 x2), committed notebook run (`vanshika72/notebookf4eb80a172`, Version 1).

## 1. What was run

Each model produced one embedding vector per galaxy image. A Local Outlier Factor (LOF, scikit-learn, `n_neighbors=20`) model was fit on each model's full set of 61,578 embeddings, producing one anomaly score per galaxy per model (higher score = more of an outlier in that model's embedding space). These scores involve no human labels at all — they only depend on how each model represents the images.

To check whether a model's anomaly score means anything, each model's scores were compared against real Galaxy Zoo 2 volunteer votes using Spearman rank correlation. Two kinds of real labels were used:

- **Class6.1** — the fraction of volunteers who said the galaxy has *anything* odd about it.
- **Class8.1–Class8.7** — among galaxies flagged as odd, the fraction of volunteers who said the odd feature was a specific *kind*: Ring, Lens/Arc, Disturbed, Irregular, Other, Merger, or Dust Lane.

Correlations were computed across the full 61,578-galaxy sample for every label (not restricted to galaxies already flagged as odd), which avoids an artificial correlation boost from range restriction.

## 2. Dataset scale per category

How many galaxies in the full dataset actually carry each label, at two vote-fraction thresholds (>0.3 = majority-leaning, >0.5 = majority):

| Label | Meaning | n (vote fraction > 0.3) | n (vote fraction > 0.5) |
|---|---|---|---|
| Class6.1 | Any odd feature | 16,917 | 8,463 |
| Class8.1 | Ring | 1,869 | 886 |
| Class8.2 | Lens_or_Arc | 34 | 4 |
| Class8.3 | Disturbed | 307 | 16 |
| Class8.4 | Irregular | 1,450 | 301 |
| Class8.5 | Other | 2,067 | 202 |
| Class8.6 | Merger | 2,648 | 1,022 |
| Class8.7 | Dust_Lane | 112 | 27 |

Lens_or_Arc and Dust_Lane are rare categories even at this full scale — their correlations below should be read as exploratory, not as reliable estimates.

## 3. Full results: Spearman correlation, LOF score vs. real volunteer votes

n = 61,578 for every row (all p-values from the full sample; "—" filtering was not applied).

| Model | Label | Meaning | Spearman r | p-value |
|---|---|---|---|---|
| Zoobot | Class6.1 | Any odd feature | 0.216 | <0.0001 |
| Zoobot | Class8.1 | Ring | -0.005 | 0.2169 |
| Zoobot | Class8.2 | Lens_or_Arc | 0.089 | <0.0001 |
| Zoobot | Class8.3 | Disturbed | 0.068 | <0.0001 |
| Zoobot | Class8.4 | Irregular | 0.051 | <0.0001 |
| Zoobot | Class8.5 | Other | 0.227 | <0.0001 |
| Zoobot | Class8.6 | Merger | 0.205 | <0.0001 |
| Zoobot | Class8.7 | Dust_Lane | 0.051 | <0.0001 |
| CLIP | Class6.1 | Any odd feature | 0.242 | <0.0001 |
| CLIP | Class8.1 | Ring | -0.013 | 0.0012 |
| CLIP | Class8.2 | Lens_or_Arc | 0.046 | <0.0001 |
| CLIP | Class8.3 | Disturbed | 0.120 | <0.0001 |
| CLIP | Class8.4 | Irregular | 0.094 | <0.0001 |
| CLIP | Class8.5 | Other | 0.212 | <0.0001 |
| CLIP | Class8.6 | Merger | 0.166 | <0.0001 |
| CLIP | Class8.7 | Dust_Lane | 0.056 | <0.0001 |
| DINOv2 | Class6.1 | Any odd feature | 0.150 | <0.0001 |
| DINOv2 | Class8.1 | Ring | -0.006 | 0.1663 |
| DINOv2 | Class8.2 | Lens_or_Arc | 0.052 | <0.0001 |
| DINOv2 | Class8.3 | Disturbed | 0.055 | <0.0001 |
| DINOv2 | Class8.4 | Irregular | 0.030 | <0.0001 |
| DINOv2 | Class8.5 | Other | 0.140 | <0.0001 |
| DINOv2 | Class8.6 | Merger | 0.113 | <0.0001 |
| DINOv2 | Class8.7 | Dust_Lane | 0.052 | <0.0001 |

**Best model per category** (highest Spearman r, excluding Ring where all three are effectively zero/negative):

| Category | Best model | r | Runner-up | r |
|---|---|---|---|---|
| Any odd feature (overall) | CLIP | 0.242 | Zoobot | 0.216 |
| Ring | None track it | ~0 | — | — |
| Lens_or_Arc* | Zoobot | 0.089 | DINOv2 | 0.052 |
| Disturbed | CLIP | 0.120 | Zoobot | 0.068 |
| Irregular | CLIP | 0.094 | Zoobot | 0.051 |
| Other | Zoobot | 0.227 | CLIP | 0.212 |
| Merger | Zoobot | 0.205 | CLIP | 0.166 |
| Dust_Lane | CLIP | 0.056 | Zoobot / DINOv2 | 0.051 / 0.052 |

*Lens_or_Arc has only 34 galaxies in the full sample at this threshold — treat as exploratory.

## 4. Interpretation

A smaller, 2,000-image pilot run earlier in this project suggested a simple story: the astronomy-specific model (Zoobot) beats both general-purpose models (CLIP, DINOv2) across the board. At full scale, across all 61,578 images, that story does not hold uniformly:

- **Zoobot leads** on Merger, Other, and (within the small-sample caveat) Lens_or_Arc — categories involving large-scale structural or compositional anomalies that astronomy-specific training likely emphasizes.
- **CLIP leads** on Disturbed and Irregular, and edges out Zoobot slightly on the pooled "any odd feature" measure (0.242 vs. 0.216) — categories closer to general shape/texture irregularity, which a general-purpose visual model may capture just as well or better.
- **DINOv2 is consistently the weakest of the three**, though not dramatically so — it tracks real volunteer votes in the same direction as the other two models on every category except Ring.
- **Ring and Dust_Lane are not well captured by any of the three embedding models** — all three show near-zero (and for Ring, slightly negative) correlation. This suggests these two categories depend on a visual signal — e.g. fine-grained structure for rings, color/dust absorption for dust lanes — that none of these three embedding spaces currently emphasize.

This directly answers the project's RQ1 (does the specialist-vs-general embedding gap depend on anomaly type?): **yes**, and the direction of the gap can reverse depending on category. Domain-specific (astronomy) training does not uniformly help — it helps for some kinds of anomalies (large-scale structural ones like mergers) and not others (fine shape irregularities, and especially rings/dust lanes, where none of the three models help). That is a more actionable finding than a flat "specialist wins": it points directly at which categories need a different approach (Ring, Dust_Lane) versus which are already reasonably well served by existing general-purpose or domain embeddings (Merger, Other).

## 5. Caveats

- LOF anomaly scores are unsupervised — they never see the human labels during fitting. The correlation step is purely a validation check of whether "far from the crowd in embedding space" lines up with "volunteers called this odd/a specific kind of odd," not a trained classifier.
- Lens_or_Arc and Dust_Lane are rare categories (34 and 112 galaxies respectively above the 0.3 threshold, out of 61,578) — their correlations have much higher sampling uncertainty than the better-populated categories (Merger, Other, Ring, Irregular) and should not be over-interpreted.
- All reported correlations, while statistically significant (p<0.0001 for nearly every row, due to the large sample size), are modest in magnitude (|r| mostly 0.05–0.24). Statistical significance at this sample size does not imply the anomaly score is a reliable practical detector on its own.
- This is Part A of the planned two-part study (embedding-correlation comparison). Part B — a mechanistic look at *why* each model's score tracks or fails to track each category, using saliency/attention analysis — has not yet been run.
- The 4th planned model, Qwen2-VL-7B (a generative/VLM approach rather than an embedding approach), has not yet been run at scale; only its 2B variant's hallucination-rate results exist so far (see `guide_meeting_2026-11-20.md`).

## 6. Run details

- Source data: Kaggle "Galaxy Zoo – The Galaxy Challenge" competition dataset, `training_solutions_rev1.csv` + `images_training_rev1/`.
- Manifest: `results/pilot_manifests/full_dataset.csv` (all 61,578 galaxies, `Class6.1` + `Class8.1`–`Class8.7` columns, built by `src/select_subset.py:build_full_manifest()`).
- Scoring script: `src/anomaly_lof.py` (`run_one_model`, `main`), run via `python src/anomaly_lof.py --models zoobot,clip,dinov2 --manifest results/pilot_manifests/full_dataset.csv --data-dir /kaggle/input/competitions/galaxy-zoo-the-galaxy-challenge`.
- Raw per-image results: `results/results_lof_20261120T072221Z.csv` (184,734 rows = 61,578 galaxies x 3 models; schema: `image_id, model_name, prompt_id, answer, timestamp`). File remains on Kaggle's output storage; not yet pulled down into this local repo.
- Correlation report (source of the tables above): `results/lof_correlation_20261120T072221Z.md`.
- Run log: `results/../logs/run_lof_20261120T072221Z.log` equivalent (Kaggle-side log, reconstructed locally from the notebook's persistent output view).
