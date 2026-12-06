
# To Run python stc/data/ingest_refuge.py
import pandas as pd
from pathlib import Path
import hashlib

def calculate_sha256(file_path: str) -> str:
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while chunk := file.read(8192):
            sha256.update(chunk)

    return sha256.hexdigest()

def build_records(split: str) -> list[dict]:
    image_dir = Path(f"dataset/{split}/images")
    mask_dir = Path(f"dataset/{split}/mask")

    records = []

    for image_path in sorted(image_dir.glob("*.jpg")):
        if split == "train":
            mask_path = mask_dir / image_path.with_suffix(".bmp").name
        elif split == "val":
            mask_path = mask_dir / image_path.with_suffix(".png").name
        else:  # test
            mask_path = mask_dir / image_path.with_suffix(".bmp").name
           
        records.append(
            {
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "split": split,
                "image_hash": calculate_sha256(str(image_path)),
                "patient_id": image_path.stem,
            }
        )

    return records


def main():
    records = []

    records.extend(build_records("train"))
    records.extend(build_records("val"))
    records.extend(build_records("test"))
    records.extend(build_records("Image_Hashing"))
    records.extend(build_records("Patient_Id"))

    df = pd.DataFrame(records)

    Path("data/interim").mkdir(parents=True, exist_ok=True)

    df.to_csv(
        "data/interim/refuge_manifest.csv",
        index=False,
    )

    # Save Manifest as Parquet
    df.to_parquet(
        "data/interim/refuge_manifest.parquet",
        index=False,
    )

    print(f"Saved {len(df)} records")
    print("CSV saved to data/interim/refuge_manifest.csv")
    print("Parquet saved to data/interim/refuge_manifest.parquet")


if __name__ == "__main__":
    main()


