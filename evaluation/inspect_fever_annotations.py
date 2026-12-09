
from datasets import load_dataset

TARGET_IDS = {
    92644, 188638, 156246, 161906, 2466,
    103758, 181197, 90158, 9692, 228339,
    17274, 16880, 87570, 20752, 99302,
    131105, 211294, 5833, 198562, 140522
}

print("Loading FEVER labelled_dev...")
dataset = load_dataset(
    "fever/fever",
    "v1.0",
    split="labelled_dev"
)

print("\nFinding annotations for the 20 pilot claims...")

matched = dataset.filter(
    lambda claim_id: claim_id in TARGET_IDS,
    input_columns=["id"]
)

for record in matched:
    print("\n" + "=" * 70)
    print("Claim ID:", record["id"])
    print("Claim:", record["claim"])
    print("Label:", record["label"])
    print("Annotation ID:", record["evidence_annotation_id"])
    print("Evidence ID:", record["evidence_id"])
    print("Wikipedia page:", record["evidence_wiki_url"])
    print("Sentence ID:", record["evidence_sentence_id"])

print("\nTotal annotation records:", len(matched))
