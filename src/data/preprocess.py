# Deterministic preprocessing for GlaucoScope ROI images

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data/processed/disc_roi/roi_manifest.parquet"
EXPECTED_SIZE = (512, 512)


def resolve_roi_path(roi_path):
    path = Path(str(roi_path))

    candidates = [
        path,
        PROJECT_ROOT / path,
        PROJECT_ROOT / "data/processed/disc_roi" / path,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(f"ROI file not found: {roi_path}")


def preprocess_image(image_path):
    """Return an RGB float32 tensor with shape [3, 512, 512]."""
    with Image.open(image_path) as image:
        image = image.convert("RGB")

        if image.size != EXPECTED_SIZE:
            raise ValueError(
                f"Expected {EXPECTED_SIZE}, got {image.size}: {image_path}"
            )

        array = np.asarray(image, dtype=np.float32) / 255.0

    array = np.ascontiguousarray(array.transpose(2, 0, 1))
    return torch.from_numpy(array)


def main():
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    manifest = pd.read_parquet(MANIFEST_PATH)

    required = {"roi_path", "split", "patient_id"}
    missing = required - set(manifest.columns)

    if missing:
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")

    print("Manifest records:", len(manifest))
    print("Split counts:")
    print(manifest["split"].value_counts().to_string())

    errors = []
    sample_tensor = None

    for row in manifest.itertuples(index=False):
        try:
            image_path = resolve_roi_path(row.roi_path)
            tensor = preprocess_image(image_path)

            if tensor.shape != (3, 512, 512):
                raise ValueError(f"Unexpected shape: {tuple(tensor.shape)}")

            if not torch.isfinite(tensor).all():
                raise ValueError("Non-finite tensor values")

            if tensor.min() < 0 or tensor.max() > 1:
                raise ValueError("Pixel values outside [0, 1]")

            if sample_tensor is None:
                sample_tensor = tensor

        except Exception as exc:
            errors.append(f"{row.patient_id}: {exc}")

    print("\nImages checked:", len(manifest) - len(errors))
    print("Errors:", len(errors))

    if sample_tensor is not None:
        print("Sample tensor shape:", tuple(sample_tensor.shape))
        print("Sample tensor dtype:", sample_tensor.dtype)
        print(
            "Sample pixel range:",
            (sample_tensor.min().item(), sample_tensor.max().item()),
        )

    if errors:
        for error in errors[:20]:
            print("ERROR:", error)
        raise SystemExit("PREPROCESSING VALIDATION: FAIL")

    print("\nPREPROCESSING VALIDATION: PASS")


if __name__ == "__main__":
    main()
