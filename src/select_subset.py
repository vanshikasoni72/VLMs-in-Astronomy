"""Build two pilot manifests from Galaxy Zoo 2's real volunteer labels.

Class6.1 / Class6.2 are the actual GZ2 decision-tree vote fractions for
"Is there anything odd?" (Yes / No) — this uses real crowd-sourced labels,
not an invented heuristic.

- vlm_pilot: extreme cases (most-unanimously-odd + most-unanimously-ordinary),
  good for a human-readable qualitative demo of what the chat-style VLMs say.
- lof_pilot: a plain random sample (not pre-filtered), so the embedding-based
  anomaly scores can be correlated against Class6.1 without selection bias.
"""
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "pilot_manifests"


def build(n_vlm_per_class=25, n_lof=300, seed=42):
    df = pd.read_csv(RAW_DIR / "training_solutions_rev1.csv")

    odd = df.sort_values("Class6.1", ascending=False).head(n_vlm_per_class).copy()
    odd["human_label"] = "odd"
    ordinary = df.sort_values("Class6.2", ascending=False).head(n_vlm_per_class).copy()
    ordinary["human_label"] = "ordinary"
    vlm_pilot = pd.concat([odd, ordinary])[["GalaxyID", "Class6.1", "Class6.2", "human_label"]]

    lof_pilot = df.sample(n=n_lof, random_state=seed)[["GalaxyID", "Class6.1", "Class6.2"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vlm_pilot.to_csv(OUT_DIR / "vlm_pilot.csv", index=False)
    lof_pilot.to_csv(OUT_DIR / "lof_pilot.csv", index=False)
    print(f"vlm_pilot: {len(vlm_pilot)} rows -> {OUT_DIR / 'vlm_pilot.csv'}")
    print(f"lof_pilot: {len(lof_pilot)} rows -> {OUT_DIR / 'lof_pilot.csv'}")


# GZ2's real decision-tree columns for *which kind* of odd feature a galaxy
# has (only asked of galaxies where Class6.1 "is there anything odd" was
# answered yes). Real crowd-sourced labels, not an invented taxonomy.
CATEGORY_COLUMNS = {
    "Class8.1": "Ring",
    "Class8.2": "Lens_or_Arc",
    "Class8.3": "Disturbed",
    "Class8.4": "Irregular",
    "Class8.5": "Other",
    "Class8.6": "Merger",
    "Class8.7": "Dust_Lane",
}


def build_qwen_sample(n_background=10000, category_threshold=0.3, seed=42):
    """The ~15-18k sample from the research plan (section 5.3): every galaxy
    that clears the vote-fraction threshold on at least one odd-feature
    category, plus a random "ordinary" background set, deduplicated. Sized
    for a generative model (Qwen2-VL-7B) where full-dataset inference is
    too slow to be worth it, unlike the embedding models.
    """
    df = pd.read_csv(RAW_DIR / "training_solutions_rev1.csv")
    category_cols = list(CATEGORY_COLUMNS.keys())
    is_category_positive = (df[category_cols] > category_threshold).any(axis=1)
    category_positive = df[is_category_positive]
    background_pool = df[~is_category_positive]
    background = background_pool.sample(n=min(n_background, len(background_pool)), random_state=seed)

    sample = pd.concat([category_positive, background]).drop_duplicates(subset="GalaxyID")
    cols = ["GalaxyID", "Class6.1", "Class6.2"] + category_cols
    sample = sample[cols]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "qwen_sample.csv"
    sample.to_csv(out_path, index=False)
    print(
        f"qwen_sample: {len(sample)} rows "
        f"({is_category_positive.sum()} category-positive + {len(background)} background, "
        f"{is_category_positive.sum() + len(background) - len(sample)} overlap removed) -> {out_path}"
    )
    return out_path


def build_qwen_feasible_sample(n_per_category=300, n_background=1500, category_threshold=0.3, seed=42):
    """A generative-model-feasible sample, sized against a real measured
    throughput (7.09 s/image for Qwen2-VL-7B on a Kaggle T4 x2, from a timed
    20-image calibration run on 2026-11-26) rather than the full ~15-18k
    plan, which would take ~35 hours — far past Kaggle's 12h session cap.

    Takes up to n_per_category highest-vote-fraction galaxies per odd-feature
    category (fewer where a category has fewer real examples, e.g.
    Lens_or_Arc's 34), plus a random background set, deduplicated.
    """
    df = pd.read_csv(RAW_DIR / "training_solutions_rev1.csv")
    category_cols = list(CATEGORY_COLUMNS.keys())

    parts = []
    for col in category_cols:
        positive = df[df[col] > category_threshold].sort_values(col, ascending=False).head(n_per_category)
        parts.append(positive)
    category_sample = pd.concat(parts).drop_duplicates(subset="GalaxyID")

    is_category_positive = df["GalaxyID"].isin(category_sample["GalaxyID"])
    background_pool = df[~is_category_positive]
    background = background_pool.sample(n=min(n_background, len(background_pool)), random_state=seed)

    sample = pd.concat([category_sample, background]).drop_duplicates(subset="GalaxyID")
    cols = ["GalaxyID", "Class6.1", "Class6.2"] + category_cols
    sample = sample[cols]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "qwen_feasible_sample.csv"
    sample.to_csv(out_path, index=False)
    print(
        f"qwen_feasible_sample: {len(sample)} rows "
        f"({len(category_sample)} category-positive + {len(background)} background) -> {out_path}"
    )
    return out_path


def build_full_manifest():
    """Every galaxy in the dataset (no sampling), with its Class6.1 (any odd
    feature) and Class8.1-8.7 (which kind) vote fractions attached, so the
    embedding-based anomaly scores can be correlated against each category
    separately after the fact.
    """
    df = pd.read_csv(RAW_DIR / "training_solutions_rev1.csv")
    cols = ["GalaxyID", "Class6.1", "Class6.2"] + list(CATEGORY_COLUMNS.keys())
    full = df[cols].copy()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "full_dataset.csv"
    full.to_csv(out_path, index=False)
    print(f"full_dataset: {len(full)} rows -> {out_path}")
    return out_path


if __name__ == "__main__":
    build()
    build_full_manifest()
