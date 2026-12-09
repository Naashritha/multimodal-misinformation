
from datasets import load_dataset

TARGET_PAGES = {
    "Cheese_in_the_Trap_-LRB-TV_series-RRB-",
    "DodgeBall-COLON-_A_True_Underdog_Story"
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
    print("\nFULL TEXT:")
    print(page["text"])
    print("\nNUMBERED LINES:")
    print(page["lines"])
