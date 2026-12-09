
import pandas as pd
from datasets import load_dataset
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "fever_pilot_100.csv"

print("Loading FEVER labelled_dev dataset...")

dataset = load_dataset(
    "fever/fever",
    "v1.0",
    split="labelled_dev"
)

df = dataset.to_pandas()

# Keep one record per unique claim.
df = df[["id", "claim", "label"]].drop_duplicates(
    subset=["id"]
)

# Map FEVER labels to verifier labels.
label_mapping = {
    "SUPPORTS": "SUPPORTED",
    "REFUTES": "REFUTED",
    "NOT ENOUGH INFO": "UNCERTAIN"
}

df["ground_truth"] = df["label"].map(label_mapping)

# Select a reproducible sample from each class.
sample_counts = {
    "SUPPORTED": 34,
    "REFUTED": 33,
    "UNCERTAIN": 33
}

samples = []

for label, count in sample_counts.items():

    class_df = df[df["ground_truth"] == label]

    if len(class_df) < count:
        raise ValueError(
            f"Not enough claims for {label}: "
            f"found {len(class_df)}, needed {count}"
        )

    selected = class_df.sample(
        n=count,
        random_state=42
    )

    samples.append(selected)

final_df = pd.concat(samples, ignore_index=True)

# Shuffle the combined dataset reproducibly.
final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

final_df = final_df[
    ["id", "claim", "label", "ground_truth"]
]

final_df.to_csv(OUTPUT_FILE, index=False)

print("\nFEVER 100-CLAIM DATASET CREATED")
print("=" * 45)
print("Total claims:", len(final_df))
print("\nClass distribution:")
print(final_df["ground_truth"].value_counts())

print("\nSaved to:", OUTPUT_FILE)
