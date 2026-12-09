import pandas as pd

path = "evaluation/fever_tavily_primary_76/predictions.csv"
df = pd.read_csv(path)

print("\nCOLUMNS:")
print(df.columns.tolist())

print("\nERROR-RELATED ROWS:")
mask = df.astype(str).apply(
    lambda col: col.str.contains(
        "error|exception|failed|traceback",
        case=False,
        na=False
    )
).any(axis=1)

print(df[mask].to_string(index=False))

print("\nPREDICTION COUNTS:")
if "prediction" in df.columns:
    print(df["prediction"].value_counts(dropna=False))