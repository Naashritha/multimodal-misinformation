
import csv
import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent

CSV_FILE = BASE_DIR / "fever_100_gemini_final_predictions.csv"
SUMMARY_FILE = BASE_DIR / "fever_100_gemini_final_summary.json"

LABELS = ["SUPPORTED", "REFUTED", "UNCERTAIN"]
EVALUATED_LABELS = ["SUPPORTED", "REFUTED"]


def calculate_metrics(rows):

    successful = [
        r for r in rows
        if r["evaluation_status"] == "success"
    ]

    if not successful:
        return {"successful_claims": 0}

    y_true = [r["ground_truth"] for r in successful]
    y_pred = [r["prediction"] for r in successful]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=EVALUATED_LABELS,
        zero_division=0
    )

    accuracy = accuracy_score(y_true, y_pred)

    return {
        "successful_claims": len(successful),
        "correct_predictions": sum(
            a == b for a, b in zip(y_true, y_pred)
        ),
        "incorrect_predictions": sum(
            a != b for a, b in zip(y_true, y_pred)
        ),
        "accuracy": round(float(accuracy), 4),
        "macro_precision_two_classes": round(float(precision.mean()), 4),
        "macro_recall_two_classes": round(float(recall.mean()), 4),
        "macro_f1_two_classes": round(float(f1.mean()), 4),
        "class_metrics": {
            label: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i])
            }
            for i, label in enumerate(EVALUATED_LABELS)
        },
        "uncertain_predictions": y_pred.count("UNCERTAIN"),
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=LABELS
        ).tolist()
    }


def main():

    with open(CSV_FILE, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    successful = [
        r for r in rows
        if r["evaluation_status"] == "success"
    ]

    failed = [
        r for r in rows
        if r["evaluation_status"] != "success"
    ]

    summary = {
        "api_status": {
            "total_claims": len(rows),
            "successful": len(successful),
            "failed": len(failed)
        },
        "overall": calculate_metrics(rows),
        "sentence_level": calculate_metrics([
            r for r in rows
            if r["evidence_type"] == "sentence_level"
        ]),
        "page_level": calculate_metrics([
            r for r in rows
            if r["evidence_type"] == "page_level"
        ])
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nFINAL FEVER EVALUATION")
    print("=" * 55)

    for section in ["overall", "sentence_level", "page_level"]:
        result = summary[section]
        print(f"\n{section.upper()}")
        print("Successful:", result["successful_claims"])
        print("Accuracy:", result.get("accuracy", 0) * 100, "%")
        print("Macro F1:", result.get("macro_f1_two_classes", 0))
        print("Uncertain predictions:", result.get("uncertain_predictions", 0))

    print("\nAPI failures:", len(failed))
    print("Summary saved:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
