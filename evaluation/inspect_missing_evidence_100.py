
import json
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CLAIMS_FILE = BASE_DIR / "fever_pilot_100.csv"
EVIDENCE_FILE = BASE_DIR / "fever_gold_evidence_100.json"

claims_df = pd.read_csv(CLAIMS_FILE)

with open(EVIDENCE_FILE, encoding="utf-8") as file:
    evidence_data = json.load(file)

missing = [
    item for item in evidence_data
    if not item["has_gold_evidence"]
]

print("=" * 65)
print("MISSING GOLD EVIDENCE ANALYSIS")
print("=" * 65)

print("Total missing:", len(missing))

for label in ["SUPPORTED", "REFUTED", "UNCERTAIN"]:

    subset = [
        item for item in missing
        if item["ground_truth"] == label
    ]

    print(f"\n{label}: {len(subset)} claims")

    for item in subset[:10]:
        print(
            item["claim_id"],
            "|",
            item["claim"]
        )

print("\n" + "=" * 65)
print("CLAIMS WITH RECOVERED EVIDENCE")
print("=" * 65)

for label in ["SUPPORTED", "REFUTED", "UNCERTAIN"]:

    subset = [
        item for item in evidence_data
        if item["ground_truth"] == label
        and item["has_gold_evidence"]
    ]

    print(f"{label}: {len(subset)}")

print("\nDiagnostic completed.")
