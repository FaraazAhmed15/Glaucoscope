from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Load dataset manifest
df = pd.read_parquet(
    "data/interim/refuge_manifest.parquet"
)

# Select one sample
sample = df.iloc[0]

# Load image and mask
image = Image.open(sample["image_path"]).convert("RGB")
mask = Image.open(sample["mask_path"])

# Convert mask to NumPy array
mask_array = np.array(mask)

# Display sample information
print("Patient ID:", sample["patient_id"])
print("Image path:", sample["image_path"])
print("Mask path:", sample["mask_path"])

print("\nImage dimensions:", image.size)
print("Mask dimensions:", mask.size)
print("Mask data type:", mask_array.dtype)

# Analyze mask pixel distribution
print("\nMask pixel distribution:")

values, counts = np.unique(
    mask_array,
    return_counts=True
)

for value, count in zip(values, counts):
    percentage = (count / mask_array.size) * 100

    print(
        f"Value {value}: {count:,} pixels "
        f"({percentage:.2f}%)"
    )

# Create output directory
output_dir = Path("reports")
output_dir.mkdir(parents=True, exist_ok=True)

# Visualize image, mask, and overlay
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image)
axes[0].set_title("Original Retinal Image")
axes[0].axis("off")

axes[1].imshow(
    mask_array,
    cmap="gray",
    vmin=0,
    vmax=255
)
axes[1].set_title("Original Mask")
axes[1].axis("off")

axes[2].imshow(image)
axes[2].imshow(
    mask_array,
    cmap="viridis",
    alpha=0.4,
    vmin=0,
    vmax=255
)
axes[2].set_title("Mask Overlay")
axes[2].axis("off")

plt.tight_layout()

# Save visualization
output_path = output_dir / "sample_visualization.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"\nSaved visualization to: {output_path}")

plt.show()
