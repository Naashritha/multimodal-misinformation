
import json
import pandas as pd

from pathlib import Path
from datasets import load_dataset

BASE_DIR = Path(__file__).resolve().parent

CLAIMS_FILE = BASE_DIR / "fever_pilot_100.csv"
OUTPUT_FILE = BASE_DIR / "fever_gold_evidence_100.json"

print("Loading selected claims...")

claims_df = pd.read_csv(CLAIMS_FILE)

selected_ids = set(claims_df["id"].astype(int))

print("Selected claims:", len(selected_ids))

print("\nLoading FEVER annotations...")

fever = load_dataset(
    "fever/fever",
    "v1.0",
    split="labelled_dev"
)

annotations = fever.filter(
    lambda claim_id: claim_id in selected_ids,
    input_columns=["id"]
)

print("Annotation records found:", len(annotations))

# Group annotation records by claim and annotation ID.
evidence_map = {}

for row in annotations:

    claim_id = int(row["id"])

    if row["evidence_sentence_id"] == -1:
        continue

    annotation_id = row["evidence_annotation_id"]

    key = (claim_id, annotation_id)

    if key not in evidence_map:
        evidence_map[key] = []

    evidence_map[key].append({
        "page": row["evidence_wiki_url"],
        "sentence_id": row["evidence_sentence_id"]
    })

print("\nLoading Wikipedia corpus...")

wiki = load_dataset(
    "fever/fever",
    "wiki_pages",
    split="wikipedia_pages"
)

required_pages = {
    sentence["page"]
    for sentences in evidence_map.values()
    for sentence in sentences
}

print("Required Wikipedia pages:", len(required_pages))

pages = wiki.filter(
    lambda page_id: page_id in required_pages,
    input_columns=["id"]
)

page_map = {
    page["id"]: page
    for page in pages
}

print("Pages retrieved:", len(page_map))

# Extract numbered evidence sentences.
output = []

for _, claim_row in claims_df.iterrows():

    claim_id = int(claim_row["id"])

    item = {
        "claim_id": claim_id,
        "claim": claim_row["claim"],
        "ground_truth": claim_row["ground_truth"],
        "evidence_sets": [],
        "has_gold_evidence": False
    }

    matching_groups = {
        annotation_id: sentences
        for (cid, annotation_id), sentences in evidence_map.items()
        if cid == claim_id
    }

    for annotation_id, sentences in matching_groups.items():

        recovered = []

        for sentence in sentences:

            page = page_map.get(sentence["page"])

            if page is None:
                continue

            lines = page["lines"].splitlines()
            sentence_id = int(sentence["sentence_id"])

            if sentence_id < 0 or sentence_id >= len(lines):
                continue

            line = lines[sentence_id].strip()

            if not line:
                continue

            # Remove the sentence number and keep sentence text.
            parts = line.split("\t", 1)

            if len(parts) < 2:
                continue

            recovered.append({
                "page": sentence["page"],
                "sentence_id": sentence_id,
                "text": parts[1].strip()
            })

        if recovered:
            item["evidence_sets"].append({
                "annotation_id": int(annotation_id),
                "sentences": recovered
            })

    item["has_gold_evidence"] = bool(item["evidence_sets"])

    output.append(item)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(output, file, indent=4, ensure_ascii=False)

result_df = pd.DataFrame(output)

print("\n" + "=" * 50)
print("100-CLAIM GOLD EVIDENCE EXTRACTION")
print("=" * 50)

print("Total claims:", len(output))
print(
    "Claims with gold evidence:",
    sum(item["has_gold_evidence"] for item in output)
)
print(
    "Claims without recovered evidence:",
    sum(not item["has_gold_evidence"] for item in output)
)

print("\nEvidence distribution by class:")

for label in ["SUPPORTED", "REFUTED", "UNCERTAIN"]:

    subset = [
        item for item in output
        if item["ground_truth"] == label
    ]

    available = sum(
        item["has_gold_evidence"] for item in subset
    )

    print(
        f"{label}: {available}/{len(subset)} "
        "claims with recovered evidence"
    )

print("\nSaved:", OUTPUT_FILE)
