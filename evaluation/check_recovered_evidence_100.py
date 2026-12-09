
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "fever_gold_evidence_100_recovered.json"

with open(INPUT_FILE, encoding="utf-8") as file:
    claims = json.load(file)

print("=" * 75)
print("RECOVERED PAGE-LEVEL EVIDENCE INSPECTION")
print("=" * 75)

for item in claims:

    fallback = item.get("page_fallback_evidence", [])

    if not fallback:
        continue

    print("\n" + "-" * 75)
    print("ID:", item["claim_id"])
    print("CLAIM:", item["claim"])
    print("GROUND TRUTH:", item["ground_truth"])

    for evidence in fallback:

        print("\nPAGE:", evidence["page"])
        print("INTRODUCTION:")
        print(evidence["text"][:500])

print("\nInspection completed.")
