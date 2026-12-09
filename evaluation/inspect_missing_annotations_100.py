
import json
from pathlib import Path
from collections import defaultdict
from datasets import load_dataset

BASE_DIR = Path(__file__).resolve().parent

EVIDENCE_FILE = BASE_DIR / "fever_gold_evidence_100.json"

with open(EVIDENCE_FILE, encoding="utf-8") as file:
    evidence_data = json.load(file)

# Only investigate missing SUPPORTS and REFUTES claims.
missing_ids = {
    int(item["claim_id"])
    for item in evidence_data
    if not item["has_gold_evidence"]
    and item["ground_truth"] in ["SUPPORTED", "REFUTED"]
}

print("Missing SUPPORTED/REFUTED claims:", len(missing_ids))

print("\nLoading FEVER annotations...")

fever = load_dataset(
    "fever/fever",
    "v1.0",
    split="labelled_dev"
)

annotations = fever.filter(
    lambda claim_id: claim_id in missing_ids,
    input_columns=["id"]
)

grouped = defaultdict(list)

for row in annotations:
    grouped[int(row["id"])].append(row)

print("\n" + "=" * 75)
print("MISSING ANNOTATION DETAILS")
print("=" * 75)

for item in evidence_data:

    claim_id = int(item["claim_id"])

    if claim_id not in missing_ids:
        continue

    print("\n" + "-" * 75)
    print("CLAIM ID:", claim_id)
    print("CLAIM:", item["claim"])
    print("GROUND TRUTH:", item["ground_truth"])

    rows = grouped.get(claim_id, [])

    if not rows:
        print("ANNOTATIONS: No annotation records found")
        continue

    print("ANNOTATION RECORDS:", len(rows))

    for row in rows:

        print(
            "Annotation ID:", row["evidence_annotation_id"],
            "| Page:", row["evidence_wiki_url"],
            "| Sentence ID:", row["evidence_sentence_id"]
        )

print("\nInspection completed.")
