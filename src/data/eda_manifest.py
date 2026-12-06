import pandas as pd

df = pd.read_parquet(
    "data/interim/refuge_manifest.parquet"
)

print(f"Total records: {len(df)}") # 1200
print(df["split"].value_counts()) # split train 400, val 400 and test 400
