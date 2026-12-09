
from datasets import load_dataset

TARGET_PAGES = {
    "Ed_Wood_-LRB-film-RRB-",
    "Ed_Wood",
    "Southpaw_-LRB-film-RRB-",
    "The_Catcher_in_the_Rye",
    "The_Big_Read"
}

wiki = load_dataset(
    "fever/fever",
    "wiki_pages",
    split="wikipedia_pages"
)

pages = wiki.filter(
    lambda page_id: page_id in TARGET_PAGES,
    input_columns=["id"]
)

for page in pages:
    print("\n" + "=" * 80)
    print("PAGE:", page["id"])
    print("\nINTRODUCTORY TEXT:")
    print(page["text"][:1500])

    print("\nNUMBERED SENTENCES:")
    for line in page["lines"].splitlines()[:12]:
        print(line)
