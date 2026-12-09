
import csv
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.misinformation_agent.fact_verifier import verify_claim

INPUT_FILE = BASE_DIR / "fever_100_evaluation_ready.json"
PREDICTIONS_FILE = BASE_DIR / "fever_100_gemini_final_predictions.csv"

CLAIM_ID = "35914"

with open(INPUT_FILE, encoding="utf-8") as f:
    data = json.load(f)

item = next(
    x for x in data
    if str(x["claim_id"]) == CLAIM_ID
)

evidence = []

for evidence_set in item.get("evidence_sets", []):
    for sentence in evidence_set.get("sentences", []):
        evidence.append({
            "title": sentence.get("page", ""),
            "content": sentence.get("text", ""),
            "source_priority": "FEVER gold sentence evidence",
            "url": ""
        })

for page in item.get("page_fallback_evidence", []):
    evidence.append({
        "title": page.get("page", ""),
        "content": page.get("text", ""),
        "source_priority": "FEVER page introduction",
        "url": ""
    })

print("Retrying claim:", CLAIM_ID)
print("Claim:", item["claim"])
print("Ground truth:", item["ground_truth"])

result = verify_claim(item["claim"], evidence)

if not isinstance(result, dict) or result.get("status") != "success":
    print("API error:", result)
    sys.exit(1)

verdict = str(result.get("verdict", "")).upper().strip()

if verdict not in {"SUPPORTED", "REFUTED", "UNCERTAIN"}:
    print("Invalid verdict:", verdict)
    sys.exit(1)

with open(PREDICTIONS_FILE, newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

updated = False

for row in rows:
    if str(row["claim_id"]) == CLAIM_ID:
        if row["evaluation_status"] == "success":
            print("Claim already evaluated. Nothing changed.")
            sys.exit(0)

        row.update({
            "prediction": verdict,
            "evaluation_status": "success",
            "confidence": result.get("confidence", ""),
            "evidence_relevant": result.get("evidence_relevant", ""),
            "explanation": result.get("explanation", ""),
            "error": ""
        })
        updated = True

if not updated:
    raise ValueError("Claim not found in predictions CSV")

with open(PREDICTIONS_FILE, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("\nPrediction:", verdict)
print("Correct:", verdict == item["ground_truth"])
print("Successfully updated final predictions CSV.")
