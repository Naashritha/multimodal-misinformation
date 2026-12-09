from claim_extraction import extract_claims


text = """
The government banned UPI transactions from October 2026.
I think this is ridiculous and people are worried about it.
"""


result = extract_claims(text)

print("\nSTATUS:")
print(result["status"])

print("\nEXTRACTED CLAIMS:")

for i, claim in enumerate(result.get("claims", []), start=1):
    print(f"\n--- Claim {i} ---")
    print("Claim:", claim.get("claim"))
    print("Verifiable:", claim.get("verifiable"))