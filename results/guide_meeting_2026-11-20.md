# Guide Meeting Update — 2026-11-20

**Status:** 3 of 4 planned models have real results at scale. The 4th is running now.

## Model status

| Model | Role | Status |
|---|---|---|
| Zoobot | Domain specialist (embeddings) | Complete |
| CLIP | General baseline, text-supervised | Complete |
| DINOv2 | General baseline, self-supervised | Complete |
| Qwen2-VL-7B | Generative / language | Running now (Kaggle GPU); 2B version's results shown below as a preview |

## Result 1: No single model dominates — it depends on the anomaly type

Local Outlier Factor anomaly scores on the full dataset (61,578 real galaxy images, not a sample), checked against real Galaxy Zoo 2 volunteer votes for both "is this odd?" and, separately, *which kind* of odd feature (Ring, Merger, Disturbed, Irregular, Other, Dust Lane, Lens/Arc).

| Category | Best model | Note |
|---|---|---|
| Any odd feature (overall) | CLIP (0.242) | Zoobot close behind (0.216); DINOv2 lowest (0.150) |
| Merger, Other, Lens/Arc | Zoobot | Specialist model leads |
| Disturbed, Irregular | CLIP | General model leads |
| Ring, Dust Lane | None | All 3 near zero — none of the models track these |

**Interpretation:** An earlier, smaller sample (2000 images) suggested a simple story — the astronomy-specific model (Zoobot) beats general-purpose models across the board. At full scale, that story doesn't hold uniformly. Which model wins depends on the *type* of anomaly: Zoobot is better at large-scale structural anomalies (mergers), CLIP is better at others (disturbed/irregular shapes), and neither general-purpose model nor the specialist one picks up on some categories at all (rings, dust lanes) — those may need a different signal entirely (e.g. color or fine-structure features none of these embeddings emphasize). This is a more useful finding than "specialist wins": it says *where* to focus follow-up work, not just that domain training helps in general. Directly answers RQ1 (does the specialist-vs-general gap depend on anomaly type?) — yes, and the direction can reverse by category.

## Result 2: Confidence does not mean trustworthiness

Three text models asked directly whether a galaxy looks odd or ordinary, on 50 real images (a mix volunteers unanimously flagged as odd or ordinary).

| Model | Names a specific wrong object | Actually answers the question |
|---|---|---|
| BLIP-2 (version A) | 10% | 76% |
| Qwen2-VL-2B | **88%** | 76% |
| BLIP-2 (version B) | 0% | 10% |

**Takeaway:** the model that looks safest on one metric (0% wrong names) is actually the least useful — it mostly avoids answering. Qwen2-VL confidently invents a specific wrong identity most of the time. The 7B version currently running will show whether scale makes this better or worse.

## Next

- Qwen2-VL-7B full run in progress on Kaggle GPU; results to follow.
- Once complete, full 4-model comparison will be finalized.
