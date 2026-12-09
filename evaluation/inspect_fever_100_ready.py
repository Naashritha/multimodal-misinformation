
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "fever_100_evaluation_ready.json"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)

print("TOTAL CLAIMS:", len(data))

for evidence_type in ["sentence_level", "page_level"]:

    item = next(
        (
            x for x in data
            if x["evaluation_evidence_type"] == evidence_type
        ),
        None
    )

    if item is None:
        continue

    print("\n" + "=" * 70)
    print("EVIDENCE TYPE:", evidence_type)
    print("CLAIM ID:", item["claim_id"])
    print("CLAIM:", item["claim"])
    print("GROUND TRUTH:", item["ground_truth"])

    print("\nEVIDENCE SETS:")
    print(json.dumps(
        item.get("evidence_sets", []),
        indent=2,
        ensure_ascii=False
    )[:4000])

    print("\nPAGE FALLBACK EVIDENCE:")
    print(json.dumps(
        item.get("page_fallback_evidence", []),
        indent=2,
        ensure_ascii=False
    )[:2000])

print("\nInspection completed.")
