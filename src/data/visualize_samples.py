from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_parquet(
    "data/interim/refuge_manifest.parquet"
)

sample = df.iloc[0]

image = Image.open(sample["image_path"])
mask = Image.open(sample["mask_path"])

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(image)
axes[0].set_title("Image")
axes[0].axis("off")

axes[1].imshow(mask)
axes[1].set_title("Mask")
axes[1].axis("off")

plt.tight_layout()
plt.tight_layout()

plt.savefig(
    "reports/sample_visualization.png",    # it makes pictures inside reports folder
    dpi=300,
)

print("Saved sample visualization")