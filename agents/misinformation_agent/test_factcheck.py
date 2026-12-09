from factcheck_tool import search_fact_checks


claim = "The Earth is flat."

result = search_fact_checks(claim)

print("\nSTATUS:")
print(result["status"])

print("\nCLAIM:")
print(result["claim"])

print("\nFOUND:")
print(result.get("found"))

print("\nRESULTS:")

for i, item in enumerate(result.get("results", []), start=1):
    print(f"\n--- Fact Check {i} ---")
    print("Claim:", item["claim"])
    print("Publisher:", item["publisher"])
    print("Title:", item["title"])
    print("Rating:", item["rating"])
    print("URL:", item["url"])

if result["status"] == "error":
    print("\nERROR:")
    print(result["message"])
    