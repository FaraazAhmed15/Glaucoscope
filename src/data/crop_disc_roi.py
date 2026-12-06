from pathlib import Path

import cv2
import numpy as np
import pandas as pd


MANIFEST_PATH = Path("data/interim/refuge_manifest.parquet")
OUTPUT_DIR = Path("data/processed/disc_roi")
ROI_SIZE = 512

IMAGE_DIR = OUTPUT_DIR / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def get_disc_center(mask):
    """Find the center of the annotated optic disc and cup."""

    if mask is None or mask.ndim != 2:
        return None

    # REFUGE mask convention: cup=0, disc=128, background=255.
    disc_region = np.isin(mask, [0, 128]).astype(np.uint8)

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            disc_region,
            connectivity=8,
        )
    )

    if count <= 1:
        return None

    component_id = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    center_x, center_y = centroids[component_id]

    return int(round(center_x)), int(round(center_y))


def crop_with_padding(image, center_x, center_y, size):
    """Return a fixed-size crop, padding when it crosses image boundaries."""

    height, width = image.shape[:2]
    half = size // 2

    x1 = center_x - half
    y1 = center_y - half
    x2 = x1 + size
    y2 = y1 + size

    # Calculate padding required on each side.
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - width)
    pad_bottom = max(0, y2 - height)

    padded = cv2.copyMakeBorder(
        image,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_REFLECT_101,
    )

    # Shift coordinates into the padded image.
    crop_x1 = x1 + pad_left
    crop_y1 = y1 + pad_top

    crop = padded[
        crop_y1:crop_y1 + size,
        crop_x1:crop_x1 + size,
    ]

    if crop.shape[:2] != (size, size):
        raise RuntimeError(f"Unexpected crop shape: {crop.shape}")

    return crop, (x1, y1, x2, y2)


def main():
    df = pd.read_parquet(MANIFEST_PATH)

    # Process actual dataset splits only.
    df = df[df["split"].isin(["train", "val", "test"])]

    results = []

    for _, row in df.iterrows():
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print(f"FAILED TO LOAD: {row['patient_id']}")
            continue

        if image.shape[:2] != mask.shape[:2]:
            print(f"IMAGE/MASK SIZE MISMATCH: {row['patient_id']}")
            continue

        center = get_disc_center(mask)

        if center is None:
            print(f"NO DISC CENTER: {row['patient_id']}")
            continue

        center_x, center_y = center

        crop, bbox = crop_with_padding(
            image,
            center_x,
            center_y,
            ROI_SIZE,
        )

        output_path = IMAGE_DIR / f"{row['patient_id']}.png"

        if not cv2.imwrite(str(output_path), crop):
            print(f"FAILED TO SAVE: {row['patient_id']}")
            continue

        x1, y1, x2, y2 = bbox

        results.append({
            "patient_id": row["patient_id"],
            "split": row["split"],
            "source_image": str(image_path),
            "source_mask": str(mask_path),
            "roi_path": str(output_path),
            "center_x": center_x,
            "center_y": center_y,
            "crop_x1": x1,
            "crop_y1": y1,
            "crop_x2": x2,
            "crop_y2": y2,
            "roi_width": ROI_SIZE,
            "roi_height": ROI_SIZE,
            "localization_method": "ground_truth_mask",
        })

        print(f"SUCCESS: {row['patient_id']} -> {output_path}")

    results_path = OUTPUT_DIR / "roi_manifest.parquet"
    pd.DataFrame(results).to_parquet(results_path, index=False)

    print(f"\nCompleted: {len(results)} crops")
    print(f"ROI manifest: {results_path}")


if __name__ == "__main__":
    main()

# data processed are inside data/processed/disc_roi/images and data/processed/disc_roi/roi_manifest.parquet