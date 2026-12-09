"""Compare FEVER-recovered evidence with Tavily-retrieved evidence using one Gemini verifier.

Run from the project root:
    python evaluation/compare_fever_tavily.py

Expected files:
    agents/misinformation_agent/fact_verifier.py
    agents/misinformation_agent/fact_search_tool.py
    evaluation/fever_primary_76.json

The script does NOT modify either agent. It saves resumable predictions and reports
under evaluation/fever_tavily_primary_76/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

# Project-root imports work when this script is launched from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.misinformation_agent.fact_verifier import verify_claim
from agents.misinformation_agent.fact_search_tool import search_evidence

LABELS = ["SUPPORTED", "REFUTED", "UNCERTAIN"]
DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "fever_primary_76.json"
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "fever_tavily_primary_76"
PREDICTIONS_FILE = OUTPUT_DIR / "predictions.csv"
# Gemini free-tier limit is 15 requests/minute. A 5-second interval
# keeps the script below that limit (approximately 12 requests/minute).
GEMINI_REQUEST_INTERVAL_SECONDS = 5.0
GEMINI_MAX_RETRIES = 5
GEMINI_RETRY_WAIT_SECONDS = 22
_LAST_GEMINI_REQUEST_AT = 0.0


def normalize_label(value: Any) -> str:
    """Normalize common verifier label formats to the three FEVER labels."""
    if isinstance(value, dict):
        for key in ("prediction", "verdict", "label", "classification", "decision", "result"):
            if key in value:
                found = normalize_label(value[key])
                if found in LABELS:
                    return found
        return ""
    if value is None:
        return ""
    text = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "SUPPORTS": "SUPPORTED",
        "SUPPORT": "SUPPORTED",
        "REFUTES": "REFUTED",
        "REFUTE": "REFUTED",
        "NOT_ENOUGH_INFO": "UNCERTAIN",
        "NEI": "UNCERTAIN",
        "NOT_ENOUGH_INFORMATION": "UNCERTAIN",
    }
    text = aliases.get(text, text)
    # Handle outputs such as "Verdict: SUPPORTED".
    for label in LABELS:
        if label in text:
            return label
    return text if text in LABELS else ""


def extract_prediction(result: Any) -> str:
    if isinstance(result, str):
        return normalize_label(result)
    if isinstance(result, dict):
        label = normalize_label(result)
        if label:
            return label
        # Some wrappers put the structured response inside a nested field.
        for key in ("data", "response", "output", "verification"):
            if key in result:
                label = extract_prediction(result[key])
                if label:
                    return label
    return ""


def build_fever_evidence(item: dict) -> tuple[list[dict], str]:
    """Use FEVER sentence evidence; use recovered page intro only as fallback.

    Page fallback is explicitly tagged so it can be distinguished in analysis.
    NEI claims normally have no FEVER gold evidence; empty evidence is preserved.
    """
    evidence: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for evidence_set in item.get("evidence_sets", []) or []:
        for sentence in evidence_set.get("sentences", []) or []:
            page = sentence.get("page", "")
            content = sentence.get("text", "")
            key = (page, content)
            if content and key not in seen:
                seen.add(key)
                evidence.append({
                    "title": page,
                    "url": "",
                    "source_priority": 1,
                    "content": content,
                })

    if evidence:
        return evidence, "gold_sentence"

    fallback_items = item.get("page_fallback_evidence", []) or []
    for page_item in fallback_items:
        page = page_item.get("page", "")
        content = page_item.get("text", "")
        key = (page, content)
        if content and key not in seen:
            seen.add(key)
            evidence.append({
                "title": page,
                "url": "",
                "source_priority": 1,
                "content": content,
            })

    if evidence:
        return evidence, "page_fallback"
    return [], "no_recovered_evidence"


def safe_verify(claim: str, evidence: list[dict]) -> tuple[str, dict, str]:
    """Call Gemini with rate-limit pacing and retries for 429 errors."""
    global _LAST_GEMINI_REQUEST_AT

    last_result: Any = {}
    last_error = ""

    for attempt in range(1, GEMINI_MAX_RETRIES + 1):
        # Enforce a global delay between ALL Gemini calls, including retries
        # and calls from the two evidence conditions.
        elapsed = time.monotonic() - _LAST_GEMINI_REQUEST_AT
        wait_for = GEMINI_REQUEST_INTERVAL_SECONDS - elapsed
        if wait_for > 0:
            time.sleep(wait_for)

        _LAST_GEMINI_REQUEST_AT = time.monotonic()

        try:
            result = verify_claim(claim, evidence)
            last_result = result

            # fact_verifier may return an error dictionary instead of raising.
            result_status = (
                str(result.get("status", "")).lower()
                if isinstance(result, dict) else ""
            )
            result_message = (
                str(result.get("message", "")).lower()
                if isinstance(result, dict) else str(result).lower()
            )
            is_rate_limited = (
                result_status in {"resource_exhausted", "rate_limit_exceeded"}
                or "429" in result_message
                or "resource_exhausted" in result_message
                or "rate limit" in result_message
                or "quota exceeded" in result_message
            )

            if is_rate_limited:
                last_error = result_message or "Gemini rate limit exceeded"
                if attempt < GEMINI_MAX_RETRIES:
                    print(
                        f"Gemini rate limit (attempt {attempt}/{GEMINI_MAX_RETRIES}). "
                        f"Waiting {GEMINI_RETRY_WAIT_SECONDS}s before retry..."
                    )
                    time.sleep(GEMINI_RETRY_WAIT_SECONDS)
                    continue
                return "", result if isinstance(result, dict) else {"raw": str(result)}, (
                    f"Gemini rate limit persisted after {GEMINI_MAX_RETRIES} attempts: "
                    f"{last_error}"
                )

            prediction = extract_prediction(result)
            if prediction not in LABELS:
                return "", result if isinstance(result, dict) else {"raw": str(result)}, (
                    "Could not identify a valid SUPPORTED/REFUTED/UNCERTAIN field "
                    "in verifier response"
                )

            return prediction, result if isinstance(result, dict) else {"raw": str(result)}, ""

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            error_lower = last_error.lower()
            is_rate_limited = (
                "429" in error_lower
                or "resource_exhausted" in error_lower
                or "rate limit" in error_lower
                or "quota exceeded" in error_lower
            )

            if is_rate_limited and attempt < GEMINI_MAX_RETRIES:
                print(
                    f"Gemini rate limit (attempt {attempt}/{GEMINI_MAX_RETRIES}). "
                    f"Waiting {GEMINI_RETRY_WAIT_SECONDS}s before retry..."
                )
                time.sleep(GEMINI_RETRY_WAIT_SECONDS)
                continue

            return "", {}, f"Gemini verifier error: {last_error}"

    return "", last_result if isinstance(last_result, dict) else {"raw": str(last_result)}, (
        f"Gemini verification failed: {last_error}"
    )


def load_existing() -> dict[tuple[str, str], dict]:
    """Resume successful rows only; archive and remove failed attempts first."""
    if not PREDICTIONS_FILE.exists():
        return {}

    try:
        df = pd.read_csv(PREDICTIONS_FILE, dtype={"claim_id": str})
        if df.empty:
            return {}

        valid_mask = df["prediction"].isin(LABELS)
        failed_rows = df.loc[~valid_mask].copy()

        # Preserve the original CSV once before cleaning failed/incomplete rows.
        backup_file = OUTPUT_DIR / "predictions_before_retry_backup.csv"
        if not backup_file.exists():
            df.to_csv(backup_file, index=False)

        # Save failed attempts separately for audit/debugging.
        if not failed_rows.empty:
            failed_file = OUTPUT_DIR / "failed_attempts_before_retry.csv"
            failed_rows.to_csv(failed_file, index=False)

        successful = df.loc[valid_mask].copy()

        # If duplicate successful rows exist, retain the most recent one.
        successful = successful.drop_duplicates(
            subset=["claim_id", "condition"], keep="last"
        )

        # Rewrite the active file so old failures do not inflate report counts.
        successful.to_csv(PREDICTIONS_FILE, index=False)

        return {
            (str(row["claim_id"]), str(row["condition"])): row.to_dict()
            for _, row in successful.iterrows()
        }

    except Exception as exc:
        print(f"Warning: could not load existing predictions: {exc}")
        return {}


def append_prediction(row: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not PREDICTIONS_FILE.exists() or PREDICTIONS_FILE.stat().st_size == 0
    with PREDICTIONS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_condition(claim: str, evidence: list[dict], condition: str, claim_id: str,
                  ground_truth: str, evidence_type: str) -> dict:
    started = time.perf_counter()
    prediction, raw_result, error = safe_verify(claim, evidence)
    elapsed = time.perf_counter() - started
    return {
        "claim_id": str(claim_id),
        "claim": claim,
        "ground_truth": ground_truth,
        "condition": condition,
        "evidence_type": evidence_type,
        "evidence_count": len(evidence),
        "prediction": prediction,
        "correct": prediction == ground_truth,
        "latency_seconds": round(elapsed, 3),
        "error": error,
        "verifier_response": json.dumps(raw_result, ensure_ascii=False, default=str),
        "tavily_search_answer": "",
    }


def generate_reports() -> None:
    df = pd.read_csv(PREDICTIONS_FILE, dtype={"claim_id": str})
    if df.empty:
        print("No predictions found; no reports generated.")
        return

    summary_rows = []
    for condition, attempted in df.groupby("condition"):
        part = attempted[attempted["prediction"].isin(LABELS)].copy()
        if part.empty:
            print(f"No valid predictions for {condition}; skipping its metrics.")
            continue
        y_true = part["ground_truth"].tolist()
        y_pred = part["prediction"].tolist()
        summary_rows.append({
            "condition": condition,
            "claims_attempted": len(attempted),
            "claims_evaluated": len(part),
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1_3class": round(f1_score(y_true, y_pred, labels=LABELS,
                                               average="macro", zero_division=0), 4),
            "macro_f1_present_gold_classes": round(f1_score(
                y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0
            ), 4),
            "evidence_coverage": round((part["evidence_count"] > 0).mean(), 4),
            "mean_evidence_count": round(part["evidence_count"].mean(), 2),
            "uncertain_predictions": int((part["prediction"] == "UNCERTAIN").sum()),
            "api_or_parse_errors": int((attempted["error"].fillna("") != "").sum()),
            "mean_verifier_latency_seconds": round(part["latency_seconds"].mean(), 3),
        })

        report = classification_report(
            y_true, y_pred, labels=LABELS, target_names=LABELS,
            output_dict=True, zero_division=0
        )
        pd.DataFrame(report).transpose().to_csv(
            OUTPUT_DIR / f"classification_report_{condition}.csv", index=True
        )
        cm = confusion_matrix(y_true, y_pred, labels=LABELS)
        pd.DataFrame(cm, index=[f"actual_{x}" for x in LABELS],
                     columns=[f"predicted_{x}" for x in LABELS]).to_csv(
            OUTPUT_DIR / f"confusion_matrix_{condition}.csv"
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "comparison_summary.csv", index=False)

    # Paired accuracy comparison: only claims with a completed row in both conditions.
    valid_df = df[df["prediction"].isin(LABELS)].copy()
    pivot = valid_df.pivot_table(index="claim_id", columns="condition", values="correct", aggfunc="first")
    if {"FEVER", "TAVILY"}.issubset(pivot.columns):
        paired = pivot.dropna(subset=["FEVER", "TAVILY"])
        paired_summary = pd.DataFrame([{
            "paired_claims": len(paired),
            "FEVER_accuracy": round(paired["FEVER"].mean(), 4),
            "TAVILY_accuracy": round(paired["TAVILY"].mean(), 4),
            "TAVILY_minus_FEVER_accuracy": round(
                paired["TAVILY"].mean() - paired["FEVER"].mean(), 4
            ),
            "FEVER_only_correct": int(((paired["FEVER"] == True) & (paired["TAVILY"] == False)).sum()),
            "TAVILY_only_correct": int(((paired["FEVER"] == False) & (paired["TAVILY"] == True)).sum()),
        }])
        paired_summary.to_csv(OUTPUT_DIR / "paired_comparison.csv", index=False)

    print("\n=== COMPARISON SUMMARY ===")
    print(summary.to_string(index=False))
    print(f"\nSaved reports to: {OUTPUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare FEVER evidence against Tavily evidence.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="Path to fever_gold_evidence_100_recovered.json")
    parser.add_argument("--limit", type=int, default=0,
                        help="Run only the first N claims (use 3 for a small test; 0 means all).")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Additional seconds to wait between claim pairs (Gemini calls already have a 5-second global interval).")
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore existing predictions and overwrite the predictions file.")
    args = parser.parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(
            f"Dataset not found: {args.dataset}\n"
            "Place fever_gold_evidence_100_recovered.json inside the evaluation folder, "
            "or pass --dataset with its path."
        )

    with args.dataset.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError("Expected the JSON dataset to contain a list of claim records.")

    if args.no_resume and PREDICTIONS_FILE.exists():
        PREDICTIONS_FILE.unlink()
    existing = load_existing()

    if args.limit > 0:
        records = records[:args.limit]

    print(f"Loaded {len(records)} claims from {args.dataset}")
    print("Conditions: FEVER recovered evidence vs Tavily web evidence")
    print("Same Gemini verifier will be used for both conditions.\n")

    for index, item in enumerate(records, start=1):
        claim_id = str(item.get("claim_id", item.get("id", index)))
        claim = item.get("claim", "")
        ground_truth = str(item.get("ground_truth", "")).upper().strip()
        if not claim or ground_truth not in LABELS:
            print(f"Skipping malformed row {index}: claim_id={claim_id}")
            continue

        # Condition A: FEVER sentence evidence, otherwise recovered page fallback.
        fever_evidence, fever_type = build_fever_evidence(item)
        fever_key = (claim_id, "FEVER")
        if fever_key not in existing:
            print(f"[{index}/{len(records)}] FEVER | claim {claim_id}")
            row = run_condition(claim, fever_evidence, "FEVER", claim_id,
                                ground_truth, fever_type)
            append_prediction(row)
            existing[fever_key] = row

        # Condition B: Tavily independently searches the same claim.
        tavily_key = (claim_id, "TAVILY")
        if tavily_key not in existing:
            print(f"[{index}/{len(records)}] TAVILY | claim {claim_id}")
            try:
                search_result = search_evidence(claim)
                if search_result.get("status") != "success":
                    raise RuntimeError(search_result.get("message", "Tavily search failed"))
                tavily_evidence = [
                    {
                        "title": result.get("title", ""),
                        "url": result.get("url", ""),
                        "source_priority": result.get("source_priority", 1),
                        "content": result.get("content", ""),
                    }
                    for result in search_result.get("results", [])
                    if result.get("content")
                ]
                row = run_condition(claim, tavily_evidence, "TAVILY", claim_id,
                                    ground_truth, "tavily_search")
                row["tavily_search_answer"] = search_result.get("answer", "")
            except Exception as exc:
                row = {
                    "claim_id": claim_id, "claim": claim, "ground_truth": ground_truth,
                    "condition": "TAVILY", "evidence_type": "tavily_search_error",
                    "evidence_count": 0, "prediction": "", "correct": False,
                    "latency_seconds": 0, "error": f"Tavily search error: {type(exc).__name__}: {exc}",
                    "verifier_response": "", "tavily_search_answer": "",
                }
            append_prediction(row)
            existing[tavily_key] = row

        if args.delay > 0:
            time.sleep(args.delay)

    generate_reports()


if __name__ == "__main__":
    main()
