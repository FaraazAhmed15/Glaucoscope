from pathlib import Path

import cv2
import numpy as np
import pandas as pd

manifest = pd.read_parquet(
    "data/processed/disc_roi/roi_manifest.parquet"
)

errors = []
checked = 0

for _, row in manifest.iterrows():
    path = Path(row["roi_path"])
    image = cv2.imread(str(path))

    if image is None:
        errors.append(f"Missing or unreadable: {path}")
        continue

    if image.shape != (512, 512, 3):
        errors.append(f"Unexpected shape {image.shape}: {path}")
        continue

    checked += 1

print("Manifest records:", len(manifest))
print("Valid crop files:", checked)
print("Errors:", len(errors))

for error in errors[:20]:
    print("ERROR:", error)

print("\nCrop validation:", "PASS" if not errors else "FAIL")

# Inspect the actual mask encoding before trusting all centers.
row = manifest.iloc[0]
mask = cv2.imread(
    str(row["source_mask"]),
    cv2.IMREAD_GRAYSCALE,
)

if mask is not None:
    values, counts = np.unique(mask, return_counts=True)

    print("\nMask pixel distribution:")
    for value, count in zip(values, counts):
        print(f"{value}: {count:,} ({count / mask.size:.2%})")

    print("\nVerify the mask encoding against the dataset annotations.")
