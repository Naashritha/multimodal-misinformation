from fact_search_tool import search_evidence


claim = "The Earth is flat."

result = search_evidence(claim)

print("\nSTATUS:")
print(result["status"])

print("\nCLAIM:")
print(result["claim"])

print("\nTAVILY ANSWER:")
print(result["answer"])

print("\nRANKED SOURCES:")

for i, source in enumerate(result["results"], start=1):
    print(f"\n--- Source {i} ---")
    print("Title:", source["title"])
    print("Domain:", source["domain"])
    print("Priority:", source["source_priority"])
    print("URL:", source["url"])
    print("Content:", source["content"][:300])