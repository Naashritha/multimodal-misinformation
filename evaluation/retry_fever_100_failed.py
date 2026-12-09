
import json
import csv
import time
import sys
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("RETRY SCRIPT STARTED", flush=True)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))

INPUT_FILE = BASE_DIR / "fever_100_evaluation_ready.json"
PREVIOUS_FILE = BASE_DIR / "fever_100_gemini_diagnostic.csv"

OUTPUT_FILE = BASE_DIR / "fever_100_gemini_final_predictions.csv"
SUMMARY_FILE = BASE_DIR / "fever_100_gemini_final_summary.json"

LABELS = ["SUPPORTED", "REFUTED", "UNCERTAIN"]
DELAY_SECONDS = 6

FIELDNAMES = [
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

# --------------------------------------------------
# IMPORT VERIFIER
# --------------------------------------------------

print("Loading fact verifier...", flush=True)

from agents.misinformation_agent.fact_verifier import verify_claim

print("Fact verifier imported successfully.", flush=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def load_previous_results():

    if not PREVIOUS_FILE.exists():
        raise FileNotFoundError(
            f"Previous CSV not found: {PREVIOUS_FILE}"
        )

    with open(
        PREVIOUS_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        return {
            str(row["claim_id"]): row
            for row in reader
        }


# --------------------------------------------------
# EXTRACT EVIDENCE
# --------------------------------------------------

def extract_evidence(item):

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
            "evidence_relevant": "",
            "explanation": "",
            "error": "No evidence found"
        }

    try:

        result = verify_claim(claim, evidence)

        if not isinstance(result, dict):

            return {
                "evaluation_status": "error",
                "prediction": "",
                "confidence": "",
                "evidence_relevant": "",
                "explanation": "",
                "error": "Invalid verifier response"
            }

        if result.get("status") != "success":

            return {
                "evaluation_status": "error",
                "prediction": "",
                "confidence": "",
                "evidence_relevant": "",
                "explanation": "",
                "error": result.get("message", "Unknown API error")
            }

        verdict = str(
            result.get("verdict", "")
        ).upper().strip()

        if verdict not in LABELS:

            return {
                "evaluation_status": "error",
                "prediction": "",
                "confidence": "",
                "evidence_relevant": "",
                "explanation": "",
                "error": f"Invalid verdict: {verdict}"
            }

        return {
            "evaluation_status": "success",
            "prediction": verdict,
            "confidence": result.get("confidence", ""),
            "evidence_relevant": result.get("evidence_relevant", ""),
            "explanation": result.get("explanation", ""),
            "error": ""
        }

    except Exception as error:

        return {
            "evaluation_status": "error",
            "prediction": "",
            "confidence": "",
            "evidence_relevant": "",
            "explanation": "",
            "error": str(error)
        }


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(rows):

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

def calculate_metrics(rows, title):

    successful = [
        row for row in rows
        if row["evaluation_status"] == "success"
    ]

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    print("Successful evaluations:", len(successful))

    if not successful:
        return {
            "number_of_successful_claims": 0
        }

    y_true = [row["ground_truth"] for row in successful]
    y_pred = [row["prediction"] for row in successful]

    accuracy = accuracy_score(y_true, y_pred)

    print("\nClassification report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    ))

    print("Accuracy:", round(accuracy * 100, 2), "%")

    # Count gold labels
    gold_counts = {
        label: y_true.count(label)
        for label in LABELS
    }

    # Count abstentions
    uncertain_predictions = y_pred.count("UNCERTAIN")

    decided = [
        row for row in successful
        if row["prediction"] in ["SUPPORTED", "REFUTED"]
    ]

    selective_accuracy = None

    if decided:

        selective_accuracy = accuracy_score(
            [row["ground_truth"] for row in decided],
            [row["prediction"] for row in decided]
        )

    coverage = (
        len(decided) / len(successful)
        if successful else 0
    )

    return {
        "number_of_successful_claims": len(successful),
        "accuracy": round(float(accuracy), 4),
        "gold_class_counts": gold_counts,
        "uncertain_predictions": uncertain_predictions,
        "selective_accuracy": (
            round(float(selective_accuracy), 4)
            if selective_accuracy is not None else None
        ),
        "coverage": round(float(coverage), 4),
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS
        ).tolist()
    }


# --------------------------------------------------
# MAIN RETRY PROCESS
# --------------------------------------------------

def main():

    print("\nLoading evaluation dataset...", flush=True)

    data = load_data()
    previous = load_previous_results()

    print("Total claims in dataset:", len(data))
    print("Previous result rows:", len(previous))

    results_by_id = {}

    # Preserve all previous successful predictions.
    for item in data:

        claim_id = str(item["claim_id"])
        old_row = previous.get(claim_id)

        if (
            old_row
            and old_row.get("evaluation_status") == "success"
        ):

            results_by_id[claim_id] = {
                key: old_row.get(key, "")
                for key in FIELDNAMES
            }

        else:

            results_by_id[claim_id] = {
                "claim_id": claim_id,
                "claim": item["claim"],
                "ground_truth": item["ground_truth"],
                "prediction": "",
                "evidence_type": item["evaluation_evidence_type"],
                "evaluation_status": "error",
                "confidence": "",
                "evidence_relevant": "",
                "explanation": "",
                "error": (
                    old_row.get("error", "Previous request failed")
                    if old_row else "No previous result"
                )
            }

    # Select only failed claims.
    retry_items = []

    for item in data:

        claim_id = str(item["claim_id"])

        if (
            results_by_id[claim_id]["evaluation_status"]
            != "success"
        ):
            retry_items.append(item)

    successful_before = len(data) - len(retry_items)

    print("\nAlready successful:", successful_before)
    print("Claims to retry:", len(retry_items))
    print("Delay between calls:", DELAY_SECONDS, "seconds")

    # --------------------------------------------------
    # RETRY FAILED CLAIMS
    # --------------------------------------------------

    for index, item in enumerate(retry_items, start=1):

        claim_id = str(item["claim_id"])

        print("\n" + "-" * 65)
        print(f"Retry [{index}/{len(retry_items)}]")
        print("Claim ID:", claim_id)
        print("Claim:", item["claim"])
        print("Expected:", item["ground_truth"])

        output = evaluate_claim(item)

        results_by_id[claim_id] = {
            "claim_id": claim_id,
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

        if output["evaluation_status"] == "success":

            print("Gemini prediction:", output["prediction"])
            print("Confidence:", output["confidence"])

        else:

            print("API error:", output["error"])

        # Save after every request.
        ordered_results = [
            results_by_id[str(source["claim_id"])]
            for source in data
        ]

        save_results(ordered_results)

        print("Progress saved.")

        if index < len(retry_items):

            print(
                f"Waiting {DELAY_SECONDS} seconds..."
            )

            time.sleep(DELAY_SECONDS)

    # --------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------

    results = [
        results_by_id[str(item["claim_id"])]
        for item in data
    ]

    save_results(results)

    successful = [
        row for row in results
        if row["evaluation_status"] == "success"
    ]

    failed = [
        row for row in results
        if row["evaluation_status"] != "success"
    ]

    print("\n" + "=" * 65)
    print("FINAL API STATUS")
    print("=" * 65)

    print("Total claims:", len(results))
    print("Successful:", len(successful))
    print("Failed:", len(failed))

    success_rate = (
        len(successful) / len(results) * 100
        if results else 0
    )

    print("API success rate:", round(success_rate, 2), "%")

    # --------------------------------------------------
    # OVERALL AND EVIDENCE-LEVEL METRICS
    # --------------------------------------------------

    summary = {}

    summary["api_status"] = {
        "total_claims": len(results),
        "successful": len(successful),
        "failed": len(failed),
        "success_rate": round(success_rate, 2)
    }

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
        "SENTENCE-LEVEL RESULTS"
    )

    summary["page_level"] = calculate_metrics(
        page_rows,
        "PAGE-LEVEL RESULTS"
    )

    # --------------------------------------------------
    # INCORRECT PREDICTIONS
    # --------------------------------------------------

    incorrect = [
        row for row in successful
        if row["ground_truth"] != row["prediction"]
    ]

    print("\n" + "=" * 65)
    print("INCORRECT PREDICTIONS")
    print("=" * 65)

    for row in incorrect:

        print("\nClaim ID:", row["claim_id"])
        print("Claim:", row["claim"])
        print("Expected:", row["ground_truth"])
        print("Predicted:", row["prediction"])
        print("Explanation:", row["explanation"])

    print("\nTotal incorrect:", len(incorrect))
    print("Total correct:", len(successful) - len(incorrect))

    # --------------------------------------------------
    # REMAINING FAILURES
    # --------------------------------------------------

    if failed:

        print("\nCLAIMS STILL FAILED:")

        for row in failed:

            print(
                row["claim_id"],
                "->",
                row["error"]
            )

    # Save final summary.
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

    print("\nFinal predictions:", OUTPUT_FILE)
    print("Final summary:", SUMMARY_FILE)
    print("\nRETRY PROCESS COMPLETED")


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    main()
