
import pandas as pd
from datasets import load_dataset
from pathlib import Path

# Project evaluation directory
BASE_DIR = Path(__file__).resolve().parent

OUTPUT_FILE = BASE_DIR / "fever_pilot_20.csv"

# FEVER label mapping
LABEL_MAPPING = {
    "SUPPORTS": "SUPPORTED",
    "REFUTES": "REFUTED",
    "NOT ENOUGH INFO": "UNCERTAIN"
}

def prepare_fever_dataset():

    print("Loading FEVER dataset...")

    dataset = load_dataset(
    "fever/fever",
    "v1.0",
    split="labelled_dev",
    trust_remote_code=True
)

    df = dataset.to_pandas()

    print("\nOriginal dataset loaded:", len(df))

    print("\nOriginal class distribution:")
    print(df["label"].value_counts())

    # Select 7 SUPPORTS claims
    supports = df[df["label"] == "SUPPORTS"].sample(
        n=7, random_state=42
    )

    # Select 7 REFUTES claims
    refutes = df[df["label"] == "REFUTES"].sample(
        n=7, random_state=42
    )

    # Select 6 NOT ENOUGH INFO claims
    uncertain = df[df["label"] == "NOT ENOUGH INFO"].sample(
        n=6, random_state=42
    )

    # Combine selected claims
    selected = pd.concat(
        [supports, refutes, uncertain],
        ignore_index=True
    )

    # Shuffle the claims
    selected = selected.sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    # Map labels to our system's verdicts
    selected["ground_truth"] = selected["label"].map(
        LABEL_MAPPING
    )

    # Keep necessary columns
    selected = selected[
        ["id", "claim", "label", "ground_truth"]
    ]

    # Save CSV
    selected.to_csv(OUTPUT_FILE, index=False)

    print("\n20-claim pilot dataset created!")

    print("\nSelected class distribution:")
    print(selected["ground_truth"].value_counts())

    print("\nSaved at:", OUTPUT_FILE)

    print("\nSample claims:")
    print(selected.to_string(index=False))


if __name__ == "__main__":
    prepare_fever_dataset()
