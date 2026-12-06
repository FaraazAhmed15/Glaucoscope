import pandas as pd
from pathlib import Path


def build_records(split: str) -> list[dict]:
    image_dir = Path(f"dataset/{split}/images")
    mask_dir = Path(f"dataset/{split}/mask")

    records = []

    for image_path in sorted(image_dir.glob("*.jpg")):
        mask_path = mask_dir / image_path.with_suffix(".bmp").name

        records.append(
            {
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "split": split,
            }
        )

    return records


def main():
    records = []

    records.extend(build_records("train"))
    records.extend(build_records("val"))
    records.extend(build_records("test"))

    df = pd.DataFrame(records)

    Path("data/interim").mkdir(parents=True, exist_ok=True)

    df.to_csv(
        "data/interim/refuge_manifest.csv",
        index=False,
    )

    print(f"Saved {len(df)} records")


if __name__ == "__main__":
    main()