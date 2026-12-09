
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent

SENTENCE_FILE = BASE_DIR / "fever_gold_evidence_100.json"
RECOVERED_FILE = BASE_DIR / "fever_gold_evidence_100_recovered.json"

OUTPUT_FILE = BASE_DIR / "fever_100_evaluation_ready.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# Load both evidence files
sentence_data = load_json(SENTENCE_FILE)
recovered_data = load_json(RECOVERED_FILE)

# Index recovered claims by claim ID
recovered_map = {
    str(item["claim_id"]): item
    for item in recovered_data
}

evaluation_data = []

sentence_count = 0
page_count = 0
missing_count = 0

for original in sentence_data:

    claim_id = str(original["claim_id"])

    # Start with the original sentence-level evidence record
    item = dict(original)

    # Find corresponding recovered record
    recovered = recovered_map.get(claim_id, {})

    # Attach page-level fallback evidence
    page_evidence = recovered.get("page_fallback_evidence", [])
    item["page_fallback_evidence"] = page_evidence

    # Determine whether sentence-level evidence exists
    sentence_evidence = (
        original.get("gold_evidence")
        or original.get("sentence_evidence")
        or original.get("evidence")
        or []
    )

    has_sentence = (
        original.get("has_gold_evidence", False)
        or bool(sentence_evidence)
    )

    has_page = bool(page_evidence)

    # Keep only claims with recovered evidence
    if has_sentence:
        item["evaluation_evidence_type"] = "sentence_level"
        sentence_count += 1

    elif has_page:
        item["evaluation_evidence_type"] = "page_level"
        page_count += 1

    else:
        missing_count += 1
        continue

    evaluation_data.append(item)


# Save the combined evaluation dataset
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(evaluation_data, file, indent=2, ensure_ascii=False)


# Print summary
print("=" * 65)
print("FEVER 100-CLAIM EVALUATION DATASET")
print("=" * 65)

print("Total original claims:", len(sentence_data))
print("Sentence-level evidence:", sentence_count)
print("Page-level evidence:", page_count)
print("Claims without recovered evidence:", missing_count)
print("Total evaluation claims:", len(evaluation_data))

print("\nEvidence type distribution:")
print(Counter(item["evaluation_evidence_type"] for item in evaluation_data))

print("\nClass distribution:")
print(Counter(item["ground_truth"] for item in evaluation_data))

print("\nSaved file:")
print(OUTPUT_FILE)

print("\nPreparation completed.")
