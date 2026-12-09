import json

input_path = "evaluation/fever_gold_evidence_100_recovered.json"
output_path = "evaluation/fever_primary_76.json"

with open(input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

primary_data = []

for item in data:
    label = item["ground_truth"]

    # Include all genuine FEVER NOT ENOUGH INFO claims
    if label == "UNCERTAIN":
        primary_data.append(item)

    # Include SUPPORTED/REFUTED only when original gold
    # sentence-level evidence is available
    elif label in ["SUPPORTED", "REFUTED"]:
        if item.get("evidence_sets"):
            primary_data.append(item)

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(primary_data, f, indent=2, ensure_ascii=False)

print("Primary dataset created:", len(primary_data))

from collections import Counter
print("Class distribution:", Counter(x["ground_truth"] for x in primary_data))