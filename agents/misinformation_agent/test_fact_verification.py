from .fact_verification_tool import fact_verify


test_claims = [
    "The Earth revolves around the Sun.",
    "The Earth is flat.",
    "A newly discovered city called Zorvia was officially recognized by the United Nations in October 2026."
]


for i, text in enumerate(test_claims, start=1):

    print("\n========================================")
    print(f"TEST {i}")
    print("========================================")

    print("\nClaim:")
    print(text)

    result = fact_verify(text)

    print("\nStatus:")
    print(result["status"])

    for claim in result.get("claims", []):

        print("\nVerdict:")
        print(claim["verdict"])

        print("\nConfidence:")
        print(claim["confidence"])

        print("\nExplanation:")
        print(claim["explanation"])

        print("\nSources:")

        for source in claim.get("sources", []):
            print(
                f"- {source.get('title', '')} "
                f"({source.get('url', '')})"
            )