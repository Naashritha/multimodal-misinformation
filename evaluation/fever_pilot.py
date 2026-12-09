
import sys
import json
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Existing project functions
from agents.misinformation_agent.fact_search_tool import search_evidence
from agents.misinformation_agent.fact_verifier import verify_claim

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "fever_pilot_20.csv"
OUTPUT_FILE = BASE_DIR / "fever_pilot_predictions.csv"
EVIDENCE_FILE = BASE_DIR / "fever_pilot_evidence.json"

LABELS = ["SUPPORTED", "REFUTED", "UNCERTAIN"]


def run_fever_pilot():

    df = pd.read_csv(INPUT_FILE)

    predictions = []
    evidence_records = []

    print("\nStarting evidence-aware FEVER evaluation...\n")

    for index, row in df.iterrows():

        claim = row["claim"]
        ground_truth = row["ground_truth"]

        print("\n" + "=" * 65)
        print(f"CLAIM {index + 1}/20")
        print("=" * 65)

        print("Claim:", claim)
        print("Ground truth:", ground_truth)

        search_result = search_evidence(claim)

        evidence = []
        evidence_count = 0

        if search_result["status"] != "success":

            predicted = "UNCERTAIN"
            confidence = 0.0
            explanation = "Evidence retrieval failed."

        else:

            evidence = search_result.get("results", [])
            evidence_count = len(evidence)

            if not evidence:

                predicted = "UNCERTAIN"
                confidence = 0.0
                explanation = "No evidence retrieved."

            else:

                verification = verify_claim(claim, evidence)

                if verification["status"] == "success":

                    predicted = verification.get(
                        "verdict", "UNCERTAIN"
                    ).upper()

                    confidence = verification.get(
                        "confidence", 0.0
                    )

                    explanation = verification.get(
                        "explanation", ""
                    )

                else:

                    predicted = "UNCERTAIN"
                    confidence = 0.0
                    explanation = verification.get(
                        "message", "Verification failed."
                    )

        if predicted not in LABELS:
            predicted = "UNCERTAIN"

        predictions.append({
            "claim_id": row["id"],
            "claim": claim,
            "ground_truth": ground_truth,
            "predicted": predicted,
            "correct": predicted == ground_truth,
            "confidence": confidence,
            "evidence_count": evidence_count,
            "explanation": explanation
        })

        # Save actual retrieved evidence
        evidence_records.append({
            "claim_id": row["id"],
            "claim": claim,
            "ground_truth": ground_truth,
            "predicted": predicted,
            "sources": [
                {
                    "title": source.get("title", ""),
                    "url": source.get("url", ""),
                    "content": source.get("content", ""),
                    "source_priority": source.get(
                        "source_priority", 1
                    ),
                    "domain": source.get("domain", "")
                }
                for source in evidence
            ]
        })

        print("Predicted:", predicted)
        print("Correct:", predicted == ground_truth)
        print("Evidence count:", evidence_count)

    # Save prediction results
    results_df = pd.DataFrame(predictions)
    results_df.to_csv(OUTPUT_FILE, index=False)

    # Save complete retrieved evidence
    with open(EVIDENCE_FILE, "w", encoding="utf-8") as file:
        json.dump(
            evidence_records,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Evaluation
    print("\n" + "=" * 65)
    print("PILOT EVALUATION RESULTS")
    print("=" * 65)

    accuracy = accuracy_score(
        results_df["ground_truth"],
        results_df["predicted"]
    )

    print(f"\nAccuracy: {accuracy:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        results_df["ground_truth"],
        results_df["predicted"],
        labels=LABELS,
        zero_division=0
    ))

    print("\nFiles saved:")
    print(OUTPUT_FILE)
    print(EVIDENCE_FILE)


if __name__ == "__main__":
    run_fever_pilot()
