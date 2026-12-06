from PIL import Image
import pandas as pd

df = pd.read_parquet(
    "data/interim/refuge_manifest.parquet"
)

sizes = []

for image_path in df["image_path"]:
    with Image.open(image_path) as img:
        width, height = img.size

        sizes.append(
            {
                "width": width,
                "height": height,
            }
        )

sizes_df = pd.DataFrame(sizes)

print("\nUnique dimensions:")
print(
    sizes_df[["width", "height"]]
    .value_counts()
)

print("\nMin width:", sizes_df["width"].min())
print("Max width:", sizes_df["width"].max())

print("\nMin height:", sizes_df["height"].min())
print("Max height:", sizes_df["height"].max())

# we learned
#2124 × 2056 → 400 images
#1940 × 1940 → 400 images
#1634 × 1634 → 400 images

# Output
#Unique dimensions:
#width  height
#2124   2056      400
#1940   1940      400
#1634   1634      400
#Name: count, dtype: int64

#Min width: 1634
#Max width: 2124

#Min height: 1634
#Max height: 2056