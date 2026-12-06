
# It helps to split analysis
import pandas as pd

df = pd.read_parquet(
    "data/interim/refuge_manifest.parquet"
)

counts = df["split"].value_counts()

print("Counts")
print(counts)

print("\nPercentages")

percentages = (
    counts / len(df) * 100
)

print(percentages.round(2))

# Output
#val      400
#test     400
#Name: count, dtype: int64

#Percentages
#split
#train    33.33
#val      33.33
#test     33.33
#Name: count, dtype: float64