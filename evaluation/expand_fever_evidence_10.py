
import json
import pandas as pd
from pathlib import Path
from datasets import load_dataset

BASE_DIR = Path(__file__).resolve().parent

CSV_FILE = BASE_DIR / "fever_100_gemini_final_predictions.csv"
EVIDENCE_FILE = BASE_DIR / "fever_gold_evidence_100_recovered.json"
OUTPUT_FILE = BASE_DIR / "fever_10_local_expanded_evidence.json"

# 1. Select the 10 incorrectly predicted claims.
df = pd.read_csv(CSV_FILE)
errors = df[
    df["ground_truth"].str.upper() != df["prediction"].str.upper()
]

# 2. Load the already recovered FEVER evidence.
with open(EVIDENCE_FILE, encoding="utf-8") as f:
    original_evidence = json.load(f)

evidence_by_id = {
    int(item["claim_id"]): item
    for item in original_evidence
}

# 3. Collect page names for the 10 claims.
selected = []
required_pages = set()

for _, row in errors.iterrows():
    claim_id = int(row["claim_id"])
    item = evidence_by_id.get(claim_id, {})

    pages = set()

    for evidence_set in item.get("evidence_sets", []):
        for sentence in evidence_set.get("sentences", []):
            pages.add(sentence["page"])

    for evidence in item.get("page_fallback_evidence", []):
        pages.add(evidence["page"])

    required_pages.update(pages)

    selected.append({
        "claim_id": claim_id,
        "claim": row["claim"],
        "ground_truth": row["ground_truth"],
        "original_prediction": row["prediction"],
        "original_evidence_pages": sorted(pages),
        "additional_evidence": []
    })

print("Incorrect claims:", len(selected))
print("Existing evidence pages to retrieve:", len(required_pages))

# 4. Load FEVER Wikipedia corpus (uses local Hugging Face cache if available).
print("\nLoading FEVER Wikipedia corpus...")

wiki = load_dataset(
    "fever/fever",
    "wiki_pages",
    split="wikipedia_pages"
)

# 5. Retrieve only the required pages.
pages = wiki.filter(
    lambda page_id: page_id in required_pages,
    input_columns=["id"]
)

page_map = {page["id"]: page for page in pages}

# 6. Expand each page into its full available sentence text.
for item in selected:
    for page_name in item["original_evidence_pages"]:
        page = page_map.get(page_name)

        if page is None:
            continue

        lines = page["lines"].splitlines()
        sentences = []

        for line in lines:
            parts = line.split("\t", 1)

            if len(parts) == 2 and parts[1].strip():
                sentences.append(parts[1].strip())

        if sentences:
            item["additional_evidence"].append({
                "page": page_name,
                "text": "\n".join(sentences),
                "source": "FEVER Wikipedia corpus",
                "evidence_type": "expanded_original_evidence_page"
            })

    item["retrieved_page_count"] = len(item["additional_evidence"])

# 7. Save separately. Original files remain unchanged.
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(selected, f, indent=4, ensure_ascii=False)

print("\n========== COMPLETED ==========")
print("Claims:", len(selected))
print(
    "Claims with expanded pages:",
    sum(x["retrieved_page_count"] > 0 for x in selected)
)
print(
    "Total pages:",
    sum(x["retrieved_page_count"] for x in selected)
)
print("Saved:", OUTPUT_FILE)
