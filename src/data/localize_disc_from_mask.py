# Using annotated masks to locate the optic disc
# already created src/data/localize_disc.py

from pathlib import Path

import cv2
import numpy as np
import pandas as pd


MANIFEST_PATH = Path("data/interim/refuge_manifest.parquet")
OUTPUT_DIR = Path("reports/disc_localization_gt")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def localize_disc_from_mask(mask):
    """Extract the annotated optic disc center and bounding box."""

    if mask is None or mask.ndim != 2:
        raise ValueError("Expected a readable grayscale mask.")

    # REFUGE: 128 = disc, 0 = cup, 255 = background.
    # Include the cup because it lies inside the optic disc.
    disc_region = np.isin(mask, [0, 128]).astype(np.uint8)

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            disc_region,
            connectivity=8,
        )
    )

    if count <= 1:
        return None

    # Select the largest annotated component.
    component_id = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    x = int(round(centroids[component_id, 0]))
    y = int(round(centroids[component_id, 1]))

    left = int(stats[component_id, cv2.CC_STAT_LEFT])
    top = int(stats[component_id, cv2.CC_STAT_TOP])
    width = int(stats[component_id, cv2.CC_STAT_WIDTH])
    height = int(stats[component_id, cv2.CC_STAT_HEIGHT])

    return {
        "center_x": x,
        "center_y": y,
        "left": left,
        "top": top,
        "width": width,
        "height": height,
        "area": int(stats[component_id, cv2.CC_STAT_AREA]),
    }


def main():
    df = pd.read_parquet(MANIFEST_PATH)
    results = []

    # Validate on ten training images first.
    samples = df[df["split"] == "train"].head(10)

    for _, row in samples.iterrows():
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print(f"FAILED: {row['patient_id']}")
            continue

        if image.shape[:2] != mask.shape[:2]:
            print(f"SIZE MISMATCH: {row['patient_id']}")
            continue

        location = localize_disc_from_mask(mask)

        if location is None:
            print(f"NO DISC ANNOTATION: {row['patient_id']}")
            continue

        x = location["center_x"]
        y = location["center_y"]

        preview = image.copy()

        cv2.rectangle(
            preview,
            (location["left"], location["top"]),
            (
                location["left"] + location["width"],
                location["top"] + location["height"],
            ),
            (0, 255, 0),
            3,
        )

        cv2.drawMarker(
            preview,
            (x, y),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            40,
            3,
        )

        output_path = (
            OUTPUT_DIR / f"{row['patient_id']}_gt.jpg"
        )

        cv2.imwrite(str(output_path), preview)

        results.append({
            "patient_id": row["patient_id"],
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            **location,
            "method": "ground_truth_mask",
        })

        print(
            f"{row['patient_id']}: "
            f"center=({x}, {y}), "
            f"disc_bbox=({location['left']}, "
            f"{location['top']}, "
            f"{location['width']}, "
            f"{location['height']})"
        )

    results_path = OUTPUT_DIR / "localization_results.csv"
    pd.DataFrame(results).to_csv(results_path, index=False)

    print(f"\nSaved previews to: {OUTPUT_DIR}")
    print(f"Saved coordinates to: {results_path}")
    print(f"Successfully processed: {len(results)}/{len(samples)}")


if __name__ == "__main__":
    main()
