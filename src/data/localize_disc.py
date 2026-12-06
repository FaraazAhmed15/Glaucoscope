from pathlib import Path

import cv2
import numpy as np
import pandas as pd


MANIFEST_PATH = Path("data/interim/refuge_manifest.parquet")
OUTPUT_DIR = Path("reports/disc_localization")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def localize_optic_disc(image: np.ndarray):
    """
    Estimate the optic disc center using a bright-region baseline.

    Returns:
        (center_x, center_y), confidence heuristic, processed image
    """
    if image is None:
        raise ValueError("Image could not be loaded.")

    # Resize for faster processing while preserving aspect ratio.
    original_h, original_w = image.shape[:2]
    scale = min(1024 / original_w, 1024 / original_h)

    resized = cv2.resize(
        image,
        (int(original_w * scale), int(original_h * scale)),
        interpolation=cv2.INTER_AREA,
    )

    # Green channel often provides useful retinal contrast.
    green = resized[:, :, 1]

    # Smooth local noise.
    blurred = cv2.GaussianBlur(green, (0, 0), sigmaX=15)

    # Candidate bright regions.
    threshold = np.percentile(blurred, 99)
    binary = (blurred >= threshold).astype(np.uint8)

    # Remove tiny isolated regions.
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(binary, connectivity=8)
    )

    if count <= 1:
        return None, 0.0, resized

    # Choose the largest bright candidate.
    candidates = []

    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= 10:
            candidates.append((area, i))

    if not candidates:
        return None, 0.0, resized

    _, best_label = max(candidates, key=lambda item: item[0])

    center_x, center_y = centroids[best_label]

    # Map coordinates back to the original image.
    center_x = int(round(center_x / scale))
    center_y = int(round(center_y / scale))

    return (center_x, center_y), 0.1, resized


def main():
    df = pd.read_parquet(MANIFEST_PATH)

    # Begin with a small sample for visual validation.
    sample_df = df[df["split"] == "train"].head(10)

    results = []

    for _, row in sample_df.iterrows():
        image_path = Path(row["image_path"])
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"FAILED: {image_path}")
            continue

        center, confidence, _ = localize_optic_disc(image)

        if center is None:
            print(f"No candidate found: {row['patient_id']}")
            continue

        x, y = center

        # Draw estimated center and a diagnostic circle.
        preview = image.copy()

        cv2.circle(preview, (x, y), 35, (0, 0, 255), 3)
        cv2.drawMarker(
            preview,
            (x, y),
            (0, 255, 0),
            cv2.MARKER_CROSS,
            40,
            3,
        )

        output_path = (
            OUTPUT_DIR / f"{row['patient_id']}_localization.jpg"
        )

        cv2.imwrite(str(output_path), preview)

        results.append(
            {
                "patient_id": row["patient_id"],
                "image_path": str(image_path),
                "center_x": x,
                "center_y": y,
                "confidence_heuristic": confidence,
                "method": "bright_region_baseline",
            }
        )

        print(
            f"{row['patient_id']}: "
            f"estimated center=({x}, {y})"
        )

    results_path = OUTPUT_DIR / "localization_results.csv"

    pd.DataFrame(results).to_csv(results_path, index=False)

    print(f"\nPreviews saved to: {OUTPUT_DIR}")
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main()
