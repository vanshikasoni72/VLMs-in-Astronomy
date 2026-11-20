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
