from PIL import Image
import numpy as np
import pandas as pd

df = pd.read_parquet(
    "data/interim/refuge_manifest.parquet"
)

coverages = []

for mask_path in df["mask_path"]:
    mask = np.array(
        Image.open(mask_path)
    )

    foreground = np.count_nonzero(mask)
    total = mask.size

    coverage = (
        foreground / total
    ) * 100

    coverages.append(coverage)

coverages = np.array(coverages)

print(f"Average coverage: {coverages.mean():.2f}%")
print(f"Minimum coverage: {coverages.min():.2f}%")
print(f"Maximum coverage: {coverages.max():.2f}%")

# Output
# Average coverage: 99.59% 
# Minimum coverage: 98.32%
# Maximum coverage: 99.95%
# Note: this is unusal coz coverage is 99% .usually it will be around 2 - 20 % should be handled during pre-processing

# Why these coz we are looking for coverage is non-zero, No masks are empty and No strange values
