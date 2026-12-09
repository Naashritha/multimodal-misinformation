
import json
import pandas as pd
from pathlib import Path
from collections import defaultdict
from datasets import load_dataset

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "fever_pilot_20.csv"
OUTPUT_FILE = BASE_DIR / "fever_gold_evidence.json"

# Load the 20 pilot claims
pilot_df = pd.read_csv(INPUT_FILE)

target_ids = set(pilot_df["id"].astype(int))

print("Loading FEVER annotations...")

annotations = load_dataset(
    "fever/fever",
    "v1.0",
    split="labelled_dev"
)

# Keep only annotations belonging to our 20 claims
matched = annotations.filter(
    lambda claim_id: claim_id in target_ids,
    input_columns=["id"]
)

# Collect all Wikipedia page IDs required
required_pages = set(
    page
    for page in matched["evidence_wiki_url"]
    if page
)

print("Required Wikipedia pages:", len(required_pages))

print("\nLoading Wikipedia corpus...")
wiki = load_dataset(
    "fever/fever",
    "wiki_pages",
    split="wikipedia_pages"
)

# Retrieve only pages needed for these claims
print("Finding required pages...")

pages = wiki.filter(
    lambda page_id: page_id in required_pages,
    input_columns=["id"]
)

page_map = {
    page["id"]: page["lines"]
    for page in pages
}

print("Pages retrieved:", len(page_map))


def extract_sentence(lines, sentence_id):
    """Extract a sentence using its original FEVER line number."""

    if sentence_id < 0 or not lines:
        return None

    for line in lines.splitlines():
        parts = line.split("\t", 2)

        if len(parts) >= 2:
            try:
                line_id = int(parts[0])
            except ValueError:
                continue

            if line_id == sentence_id:
                return parts[1].strip()

    return None


# Group evidence by claim and annotation ID.
# Different annotation IDs represent alternative evidence annotations.
results = []

for _, claim_row in pilot_df.iterrows():

    claim_id = int(claim_row["id"])
    claim = claim_row["claim"]
    ground_truth = claim_row["ground_truth"]

    claim_records = [
        record for record in matched
        if int(record["id"]) == claim_id
    ]

    annotation_groups = defaultdict(list)

    for record in claim_records:
        annotation_groups[
            record["evidence_annotation_id"]
        ].append(record)

    evidence_sets = []

    for annotation_id, records in annotation_groups.items():

        sentences = []

        for record in records:

            page_id = record["evidence_wiki_url"]
            sentence_id = int(record["evidence_sentence_id"])

            if sentence_id < 0:
                continue

            lines = page_map.get(page_id, "")

            sentence = extract_sentence(
                lines,
                sentence_id
            )

            if sentence:
                sentences.append({
                    "page": page_id,
                    "sentence_id": sentence_id,
                    "text": sentence
                })

        # Avoid duplicate sentences within an annotation
        unique = {}
        for sentence in sentences:
            key = (
                sentence["page"],
                sentence["sentence_id"]
            )
            unique[key] = sentence

        if unique:
            evidence_sets.append({
                "annotation_id": annotation_id,
                "sentences": list(unique.values())
            })

    results.append({
        "claim_id": claim_id,
        "claim": claim,
        "ground_truth": ground_truth,
        "evidence_sets": evidence_sets,
        "has_gold_evidence": len(evidence_sets) > 0
    })

    print("\n" + "=" * 65)
    print("Claim ID:", claim_id)
    print("Claim:", claim)
    print("Label:", ground_truth)

    if evidence_sets:
        for evidence_set in evidence_sets:
            print(
                "\nAnnotation:",
                evidence_set["annotation_id"]
            )

            for sentence in evidence_set["sentences"]:
                print(
                    f"  [{sentence['page']}, "
                    f"line {sentence['sentence_id']}] "
                    f"{sentence['text']}"
                )
    else:
        print("No usable original evidence sentence found.")


with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        results,
        file,
        indent=4,
        ensure_ascii=False
    )

total_with_evidence = sum(
    item["has_gold_evidence"] for item in results
)

print("\n" + "=" * 65)
print("EXTRACTION SUMMARY")
print("=" * 65)
print("Total claims:", len(results))
print("Claims with recovered evidence:", total_with_evidence)
print("Claims without recovered evidence:", len(results) - total_with_evidence)
print("Saved:", OUTPUT_FILE)
