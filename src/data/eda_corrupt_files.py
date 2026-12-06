from PIL import Image
import pandas as pd

df = pd.read_parquet(
    "data/interim/refuge_manifest.parquet"
)

corrupt_images = 0
corrupt_masks = 0

for _, row in df.iterrows():

    try:
        with Image.open(row["image_path"]) as img:
            img.verify()
    except Exception:
        corrupt_images += 1
        print(
            f"Corrupt image: "
            f"{row['image_path']}"
        )

    try:
        with Image.open(row["mask_path"]) as mask:
            mask.verify()
    except Exception:
        corrupt_masks += 1
        print(
            f"Corrupt mask: "
            f"{row['mask_path']}"
        )

print()
print(f"Corrupt images: {corrupt_images}")# Corrupt images: 0

print(f"Corrupt masks: {corrupt_masks}")# Corrupt masks: 0
