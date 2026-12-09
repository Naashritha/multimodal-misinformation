
import json
import sys
import time
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# Project imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.misinformation_agent.fact_verifier import verify_claim

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "fever_10_local_expanded_evidence.json"
OUTPUT_JSON = BASE_DIR / "fever_10_expanded_predictions.json"
OUTPUT_CSV = BASE_DIR / "fever_10_expanded_predictions.csv"

with open(INPUT_FILE, encoding="utf-8") as f:
    claims = json.load(f)

print("=" * 60)
print("FEVER EXPANDED EVIDENCE EVALUATION")
print("=" * 60)
print("Claims:", len(claims))

results = []

for index, item in enumerate(claims, start=1):

    claim_id = item["claim_id"]
    claim = item["claim"]
    ground_truth = item["ground_truth"]

   
    evidence = [
    {
        "title": page["page"],
        "url": "",
        "source_priority": 1,
        "content": page["text"]
    }
    for page in item["additional_evidence"]
]

    print(f"\n[{index}/{len(claims)}] Claim ID: {claim_id}")
    print("Claim:", claim)

    try:
        response = verify_claim(claim, evidence)

        status = response.get("status", "unknown")

        if status != "success":
            print("API/verification error:", response)
            prediction = None
        else:
            prediction = str(
                response.get("verdict", "UNCERTAIN")
            ).upper()

            print("Ground truth:", ground_truth)
            print("Prediction:", prediction)

    except Exception as error:
        status = "error"
        prediction = None
        response = {"message": str(error)}
        print("Error:", error)

    results.append({
        "claim_id": claim_id,
        "claim": claim,
        "ground_truth": ground_truth,
        "original_prediction": item["original_prediction"],
        "expanded_prediction": prediction,
        "status": status,
        "confidence": response.get("confidence"),
        "evidence_relevant": response.get("evidence_relevant"),
        "explanation": response.get("explanation"),
        "retrieved_pages": item["retrieved_page_count"],
        "error": response.get("message")
    })

    # Respect the Gemini free-tier request limit.
    if index < len(claims):
        time.sleep(6)

# Save all responses, including failures.
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT_CSV, index=False)

# Evaluate successful responses only.
valid = result_df[
    (result_df["status"] == "success") &
    (result_df["expanded_prediction"].notna())
].copy()

print("\n" + "=" * 60)
print("EXPANDED EVIDENCE RESULTS")
print("=" * 60)

print("Total claims:", len(claims))
print("Successful API responses:", len(valid))
print("Failed responses:", len(claims) - len(valid))

if len(valid) > 0:

    y_true = valid["ground_truth"]
    y_pred = valid["expanded_prediction"]

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=["SUPPORTED", "REFUTED"],
        average="macro",
        zero_division=0
    )

    print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1: {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=["SUPPORTED", "REFUTED"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_true,
        y_pred,
        labels=["SUPPORTED", "REFUTED"]
    ))

    correct = (y_true == y_pred).sum()
    uncertain = (y_pred == "UNCERTAIN").sum()

    print("\nCorrect predictions:", correct)
    print("Incorrect predictions:", len(valid) - correct)
    print("UNCERTAIN predictions:", uncertain)

    print("\nComparison with original predictions:")
    print("Original correct predictions in this subset: 0")
    print("Expanded correct predictions:", correct)

print("\nSaved files:")
print(OUTPUT_JSON)
print(OUTPUT_CSV)
