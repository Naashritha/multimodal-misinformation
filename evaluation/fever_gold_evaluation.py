
import sys
import json
import pandas as pd

from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.misinformation_agent.fact_verifier import verify_claim

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "fever_gold_evidence.json"
OUTPUT_FILE = BASE_DIR / "fever_gold_predictions.csv"

LABELS = ["SUPPORTED", "REFUTED", "UNCERTAIN"]

# These have page-level evidence but no valid sentence ID
FALLBACK_EVIDENCE = {
    2466: {
        "title": "Cheese in the Trap (TV series)",
        "content": (
            "Cheese in the Trap is a South Korean television "
            "series starring Park Hae-jin, Kim Go-eun, "
            "Seo Kang-joon and Lee Sung-kyung."
        )
    },
    131105: {
        "title": "DodgeBall: A True Underdog Story",
        "content": (
            "DodgeBall: A True Underdog Story is a 2004 "
            "American sports comedy film written and "
            "directed by Rawson Marshall Thurber."
        )
    }
}


def run_evaluation():

    with open(INPUT_FILE, encoding="utf-8") as file:
        claims = json.load(file)

    predictions = []

    for index, item in enumerate(claims, start=1):

        claim_id = int(item["claim_id"])
        claim = item["claim"]
        ground_truth = item["ground_truth"]

        evidence = []
        evidence_type = "original"

        # Choose one complete original annotation group.
        evidence_sets = item.get("evidence_sets", [])

        if evidence_sets:
            selected = min(
                evidence_sets,
                key=lambda group: len(group["sentences"])
            )

            for sentence in selected["sentences"]:
                evidence.append({
                    "title": sentence["page"],
                    "url": "",
                    "source_priority": 5,
                    "content": sentence["text"]
                })

        elif claim_id in FALLBACK_EVIDENCE:

            evidence_type = "page_fallback"

            fallback = FALLBACK_EVIDENCE[claim_id]

            evidence.append({
                "title": fallback["title"],
                "url": "",
                "source_priority": 5,
                "content": fallback["content"]
            })

        else:
            # NEI claims have no gold evidence.
            # Do not score them in this experiment.
            continue

        print("\n" + "=" * 65)
        print(f"CLAIM {index}")
        print("=" * 65)
        print("Claim:", claim)
        print("Ground truth:", ground_truth)
        print("Evidence type:", evidence_type)

        result = verify_claim(claim, evidence)

        if result.get("status") == "success":
            predicted = result.get(
                "verdict", "UNCERTAIN"
            ).upper()

            confidence = result.get("confidence", 0.0)
            explanation = result.get("explanation", "")

            status = "success"
        else:
            predicted = None
            confidence = 0.0
            explanation = result.get("message", "")
            status = "error"

        predictions.append({
            "claim_id": claim_id,
            "claim": claim,
            "ground_truth": ground_truth,
            "predicted": predicted,
            "correct": (
                predicted == ground_truth
                if predicted is not None else None
            ),
            "confidence": confidence,
            "evidence_type": evidence_type,
            "status": status,
            "explanation": explanation
        })

        print("Predicted:", predicted)
        print("Status:", status)

    results = pd.DataFrame(predictions)
    results.to_csv(OUTPUT_FILE, index=False)

    valid = results[results["status"] == "success"]

    print("\n" + "=" * 65)
    print("GOLD-EVIDENCE EVALUATION")
    print("=" * 65)

    print("Total evaluated:", len(results))
    print("Successful verifications:", len(valid))
    print("Failed verifications:", len(results) - len(valid))

    if len(valid):
        print(
            "\nAccuracy:",
            accuracy_score(
                valid["ground_truth"],
                valid["predicted"]
            )
        )

        print("\nClassification Report:")

        print(classification_report(
            valid["ground_truth"],
            valid["predicted"],
            labels=LABELS,
            zero_division=0
        ))

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    run_evaluation()
