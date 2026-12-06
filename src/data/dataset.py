# src/data/dataset.py
from pathlib import Path

import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.augment import get_transform

MANIFEST = "data/processed/disc_roi/roi_manifest_labeled.parquet"
VALID_SPLITS = ("train", "val", "test")


def load_image(path):
    """Step 1 preprocessing: RGB, 512x512 kept, float32 in [0,1], shape [3,H,W]."""
    img = Image.open(path).convert("RGB")
    return TF.pil_to_tensor(img).float() / 255.0


def _label_from_row(row):
    if "label" not in row.index or pd.isna(row["label"]):
        raise ValueError(f"No label for {row['patient_id']}")
    return int(row["label"])


class GlaucomaDataset(Dataset):
    def __init__(self, split, val_fold=0, manifest_path=MANIFEST, root=".", transform=None):
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
        df = pd.read_parquet(manifest_path)
        if split == "test":
            sel = df[df["split"] == "test"]
        elif split == "val":
            sel = df[(df["split"] == "trainval") & (df["fold"] == val_fold)]
        else:  # train = all trainval folds except the validation fold
            sel = df[(df["split"] == "trainval") & (df["fold"] != val_fold)]
        self.df = sel.reset_index(drop=True)
        self.split = split
        self.val_fold = val_fold
        self.root = Path(root)
        # Train gets augmentation, val/test get identity. Can be overridden.
        self.transform = transform if transform is not None else get_transform(split)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = load_image(self.root / row["roi_path"])
        img = self.transform(img)
        return {
            "image": img,
            "label": torch.tensor(_label_from_row(row), dtype=torch.float32),
            "patient_id": row["patient_id"],
        }

    def labels(self):
        return [_label_from_row(r) for _, r in self.df.iterrows()]


def build_dataloaders(batch_size=16, num_workers=0, seed=42, root=".", val_fold=0):
    g = torch.Generator()
    g.manual_seed(seed)
    train = GlaucomaDataset("train", val_fold=val_fold, root=root)
    val = GlaucomaDataset("val", val_fold=val_fold, root=root)
    test = GlaucomaDataset("test", root=root)
    return {
        "train": DataLoader(train, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, generator=g),
        "val": DataLoader(val, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers),
        "test": DataLoader(test, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers),
    }


if __name__ == "__main__":
    loaders = build_dataloaders(batch_size=8, val_fold=0)
    for name, dl in loaders.items():
        labels = dl.dataset.labels()
        print(f"{name}: {len(dl.dataset)} images, "
              f"glaucoma={sum(labels)}, normal={len(labels) - sum(labels)}")
    batch = next(iter(loaders["train"]))
    print("Batch image shape:", tuple(batch["image"].shape))
    print("Batch label shape:", tuple(batch["label"].shape))
    print("Batch dtype:", batch["image"].dtype)
    print("\nDATASET SMOKE TEST: PASS")