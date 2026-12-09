from fact_search_tool import search_evidence
from fact_verifier import verify_claim


claim = "The Earth is flat."

search_result = search_evidence(claim)

if search_result["status"] != "success":
    print("Tavily search failed:")
    print(search_result)
    exit()

evidence = search_result["results"]

verification = verify_claim(
    claim,
    evidence
)

print("\nVERIFICATION RESULT:")
print(verification)