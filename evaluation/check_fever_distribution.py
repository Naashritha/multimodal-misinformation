import json
from collections import defaultdict

path = "evaluation/fever_gold_evidence_100_recovered.json"

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

counts = defaultdict(lambda: {
    "Gold evidence": 0,
    "Fallback evidence": 0,
    "No evidence": 0
})

for item in data:
    label = item["ground_truth"]

    if item.get("evidence_sets"):
        category = "Gold evidence"
    elif item.get("page_fallback_evidence"):
        category = "Fallback evidence"
    else:
        category = "No evidence"

    counts[label][category] += 1

for label, values in counts.items():
    print(f"\n{label}:")
    for category, count in values.items():
        print(f"  {category}: {count}")