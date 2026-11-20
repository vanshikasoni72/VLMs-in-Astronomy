# Project Status

**Last updated:** 2026-11-20

## Thesis question

Can vision-language models (VLMs) reliably detect anomalous galaxies in Galaxy Zoo 2? Current framing (as of the research plan, `results/problem_statement_and_plan_2026-11-03.md`): a diagnostic study of *when and why* embedding-based and generative models succeed or fail at this, broken down by anomaly type (RQ1) and, planned next, by mechanism (RQ2, via saliency/attention analysis).

## Where things stand

- **Part A (embedding anomaly detection, 3 of 4 models) — done at full scale.** Zoobot, CLIP, and DINOv2 embeddings scored for anomalousness via Local Outlier Factor across the complete 61,578-image Galaxy Zoo 2 dataset, and validated against real volunteer vote fractions (Class6.1 "any odd feature" + Class8.1-8.7 "which kind"). Full results and interpretation: `results/full_dataset_lof_report_2026-11-20.md`.
  - Headline: no single model dominates across all anomaly categories. Zoobot (astronomy-specific) leads on Merger/Other; CLIP (general-purpose) leads on Disturbed/Irregular and edges out Zoobot overall; none of the three track Ring or Dust_Lane.
- **4th model (Qwen2-VL-7B)** — not yet run at full scale. Only the smaller 2B variant's hallucination-rate check (50-image pilot) is complete; see `results/guide_meeting_2026-11-20.md`, Result 2.
- **Part B (mechanistic/saliency analysis)** — not started. Planned next, per the research plan: Grad-CAM for Zoobot, attention-rollout for CLIP/DINOv2, to explain *why* each model's score does or doesn't track specific categories (especially the Ring/Dust_Lane gap found in Part A).
- Raw full-dataset LOF output (`results_lof_20261120T072221Z.csv`, 184,734 rows) currently lives on Kaggle's output storage for notebook `vanshika72/notebookf4eb80a172`; not yet downloaded into this local repo.

## Compute

- Local laptop: CPU-only, 15.4GB RAM — used for pipeline development, small-sample smoke tests, and text-model (BLIP-2, Qwen2-VL-2B) pilots.
- Kaggle (T4 x2 GPU, committed/"Save & Run All" notebooks): used for the full 61,578-image embedding run. Interactive Kaggle sessions were found unreliable for long jobs (tied to the live browser connection); committed jobs are the reliable path going forward.

## Open items

1. Run Qwen2-VL-7B at scale (full or a defined sample).
2. Start Part B (saliency/attention analysis) using the Part A per-category results as the basis for which categories to focus on.
3. Optionally pull the full raw per-image CSV down from Kaggle into the local repo.
