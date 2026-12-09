
import json
import csv
import time
import sys
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# PROJECT IMPORT
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.misinformation_agent.fact_verifier import verify_claim


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "fever_100_evaluation_ready.json"

# Separate diagnostic outputs - preserve original baseline
OUTPUT_FILE = BASE_DIR / "fever_100_gemini_diagnostic.csv"
SUMMARY_FILE = BASE_DIR / "fever_100_gemini_diagnostic_summary.json"

LABELS = ["SUPPORTED", "REFUTED", "UNCERTAIN"]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# EXTRACT EVIDENCE
# --------------------------------------------------

def extract_evidence(item):

    evidence = []

    # Sentence-level gold evidence
    for evidence_set in item.get("evidence_sets", []):

        for sentence in evidence_set.get("sentences", []):

            evidence.append({
                "title": sentence.get("page", ""),
                "content": sentence.get("text", ""),
                "source_priority": "FEVER gold sentence evidence",
                "url": ""
            })

    # Page-level fallback evidence
    for page in item.get("page_fallback_evidence", []):

        evidence.append({
            "title": page.get("page", ""),
            "content": page.get("text", ""),
            "source_priority": "FEVER page introduction",
            "url": ""
        })

    return evidence


# --------------------------------------------------
# EVALUATE ONE CLAIM
# --------------------------------------------------

def evaluate_claim(item):

    claim = item["claim"]
    evidence = extract_evidence(item)

    if not evidence:

        return {
            "evaluation_status": "error",
            "prediction": "",
            "confidence": "",
            "explanation": "",
            "evidence_relevant": "",
            "error": "No evidence found"
        }

    try:

        result = verify_claim(claim, evidence)

        # Check verifier status
        if not isinstance(result, dict):

            return {
                "evaluation_status": "error",
                "prediction": "",
                "confidence": "",
                "explanation": "",
                "evidence_relevant": "",
                "error": "Verifier returned an invalid response"
            }

        if result.get("status") != "success":

            return {
                "evaluation_status": "error",
                "prediction": "",
                "confidence": "",
                "explanation": "",
                "evidence_relevant": "",
                "error": result.get("message", "Unknown verifier error")
            }

        verdict = str(
            result.get("verdict", "")
        ).upper().strip()

        if verdict not in LABELS:

            return {
                "evaluation_status": "error",
                "prediction": "",
                "confidence": "",
                "explanation": "",
                "evidence_relevant": "",
                "error": f"Invalid verdict: {verdict}"
            }

        return {
            "evaluation_status": "success",
            "prediction": verdict,
            "confidence": result.get("confidence", ""),
            "explanation": result.get("explanation", ""),
            "evidence_relevant": result.get("evidence_relevant", ""),
            "error": ""
        }

    except Exception as error:

        return {
            "evaluation_status": "error",
            "prediction": "",
            "confidence": "",
            "explanation": "",
            "evidence_relevant": "",
            "error": str(error)
        }


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

def calculate_metrics(rows, title):

    # Exclude API failures
    rows = [
        row for row in rows
        if row["evaluation_status"] == "success"
    ]

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print("Successful evaluations:", len(rows))

    if not rows:

        print("No successful API responses.")
        return {
            "number_of_claims": 0
        }

    y_true = [row["ground_truth"] for row in rows]
    y_pred = [row["prediction"] for row in rows]

    print("\nClassification report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    ))

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")

    # Selective prediction statistics
    decided_rows = [
        row for row in rows
        if row["prediction"] in ["SUPPORTED", "REFUTED"]
    ]

    selective_accuracy = None

    if decided_rows:

        selective_accuracy = accuracy_score(
            [row["ground_truth"] for row in decided_rows],
            [row["prediction"] for row in decided_rows]
        )

    coverage = (
        len(decided_rows) / len(rows)
        if rows else 0
    )

    return {

        "number_of_successful_claims": len(rows),

        "accuracy": round(float(accuracy), 4),

        "macro_precision": round(float(precision.mean()), 4),

        "macro_recall": round(float(recall.mean()), 4),

        "macro_f1": round(float(f1.mean()), 4),

        "weighted_precision": round(float(
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=LABELS,
                average="weighted",
                zero_division=0
            )[0]
        ), 4),

        "weighted_recall": round(float(
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=LABELS,
                average="weighted",
                zero_division=0
            )[1]
        ), 4),

        "weighted_f1": round(float(
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=LABELS,
                average="weighted",
                zero_division=0
            )[2]
        ), 4),

        "selective_accuracy": (
            round(float(selective_accuracy), 4)
            if selective_accuracy is not None else None
        ),

        "coverage": round(float(coverage), 4),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS
        ).tolist()
    }


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    data = load_data()

    print("=" * 70)
    print("GEMINI FEVER 100-CLAIM DIAGNOSTIC EVALUATION")
    print("=" * 70)

    print("Total claims:", len(data))

    results = []

    for index, item in enumerate(data, start=1):

        print("\n" + "-" * 70)

        print(
            f"[{index}/{len(data)}] "
            f"Claim ID: {item['claim_id']}"
        )

        print("Claim:", item["claim"])
        print("Ground truth:", item["ground_truth"])
        print("Evidence type:", item["evaluation_evidence_type"])

        output = evaluate_claim(item)

        # Construct prediction row
        row = {

            "claim_id": item["claim_id"],

            "claim": item["claim"],

            "ground_truth": item["ground_truth"],

            "prediction": output["prediction"],

            "evidence_type": item["evaluation_evidence_type"],

            "evaluation_status": output["evaluation_status"],

            "confidence": output["confidence"],

            "evidence_relevant": output["evidence_relevant"],

            "explanation": output["explanation"],

            "error": output["error"]
        }

        results.append(row)

        if output["evaluation_status"] == "success":

            print("Gemini prediction:", output["prediction"])
            print("Confidence:", output["confidence"])

        else:

            print("Evaluation error:", output["error"])

        # Pause between API calls
        if index < len(data):
            time.sleep(5)

    # --------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------

    fieldnames = [
        "claim_id",
        "claim",
        "ground_truth",
        "prediction",
        "evidence_type",
        "evaluation_status",
        "confidence",
        "evidence_relevant",
        "explanation",
        "error"
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nPredictions saved:", OUTPUT_FILE)

    # --------------------------------------------------
    # API STATUS SUMMARY
    # --------------------------------------------------

    successful = [
        row for row in results
        if row["evaluation_status"] == "success"
    ]

    failed = [
        row for row in results
        if row["evaluation_status"] == "error"
    ]

    print("\n" + "=" * 70)
    print("EVALUATION STATUS")
    print("=" * 70)

    print("Total claims:", len(results))
    print("Successful API responses:", len(successful))
    print("Failed API responses:", len(failed))

    print(
        "API success rate:",
        round(len(successful) / len(results) * 100, 2),
        "%"
    )

    # --------------------------------------------------
    # METRICS
    # --------------------------------------------------

    summary = {}

    summary["overall"] = calculate_metrics(
        results,
        "OVERALL RESULTS"
    )

    sentence_rows = [
        row for row in results
        if row["evidence_type"] == "sentence_level"
    ]

    page_rows = [
        row for row in results
        if row["evidence_type"] == "page_level"
    ]

    summary["sentence_level"] = calculate_metrics(
        sentence_rows,
        "SENTENCE-LEVEL EVIDENCE RESULTS"
    )

    summary["page_level"] = calculate_metrics(
        page_rows,
        "PAGE-LEVEL EVIDENCE RESULTS"
    )

    summary["api_status"] = {
        "total_claims": len(results),
        "successful": len(successful),
        "failed": len(failed)
    }

    # Save summary JSON
    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )

    print("\nSummary saved:", SUMMARY_FILE)

    # --------------------------------------------------
    # INCORRECT PREDICTIONS
    # --------------------------------------------------

    incorrect = [
        row for row in successful
        if row["ground_truth"] != row["prediction"]
    ]

    print("\n" + "=" * 70)
    print("INCORRECT PREDICTIONS")
    print("=" * 70)

    for row in incorrect:

        print("\nClaim ID:", row["claim_id"])
        print("Claim:", row["claim"])
        print("Expected:", row["ground_truth"])
        print("Predicted:", row["prediction"])
        print("Evidence type:", row["evidence_type"])
        print("Explanation:", row["explanation"])

    print("\nTotal incorrect:", len(incorrect))
    print("Total correct:", len(successful) - len(incorrect))

    # --------------------------------------------------
    # FAILED CLAIMS
    # --------------------------------------------------

    if failed:

        print("\n" + "=" * 70)
        print("FAILED API CLAIMS")
        print("=" * 70)

        for row in failed:

            print("\nClaim ID:", row["claim_id"])
            print("Error:", row["error"])

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
