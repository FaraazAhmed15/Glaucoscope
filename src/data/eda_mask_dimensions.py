from PIL import Image
import pandas as pd

df = pd.read_parquet(
    "data/interim/refuge_manifest.parquet"
)

mismatches = 0

for _, row in df.iterrows():
    with Image.open(row["image_path"]) as img:
        image_size = img.size

    with Image.open(row["mask_path"]) as mask:
        mask_size = mask.size

    if image_size != mask_size:
        mismatches += 1
        print(
            f"Mismatch: "
            f"{row['image_path']} "
            f"{image_size} != {mask_size}"
        )

print(f"Total mismatches: {mismatches}")