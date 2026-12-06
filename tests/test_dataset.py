# tests/test_dataset.py
# tests/test_dataset.py
from pathlib import Path

import pytest
import torch

from src.data.dataset import GlaucomaDataset, build_dataloaders, load_image


@pytest.fixture(scope="module")
def datasets():
    return {s: GlaucomaDataset(s, val_fold=0) for s in ("train", "val", "test")}


def test_split_sizes(datasets):
    assert {k: len(v) for k, v in datasets.items()} == {"train": 256, "val": 64, "test": 80}


def test_invalid_split_raises():
    with pytest.raises(ValueError):
        GlaucomaDataset("validation")


def test_no_patient_overlap_between_splits(datasets):
    ids = {k: set(v.df["patient_id"]) for k, v in datasets.items()}
    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])


def test_no_overlap_in_any_fold():
    test_ids = set(GlaucomaDataset("test").df["patient_id"])
    for f in range(5):
        tr = set(GlaucomaDataset("train", val_fold=f).df["patient_id"])
        va = set(GlaucomaDataset("val", val_fold=f).df["patient_id"])
        assert not (tr & va) and not (tr & test_ids) and not (va & test_ids)
        assert len(tr) == 256 and len(va) == 64


def test_all_image_files_exist(datasets):
    missing = [p for d in datasets.values() for p in d.df["roi_path"] if not Path(p).exists()]
    assert not missing, f"{len(missing)} missing, e.g. {missing[:3]}"


def test_sample_format(datasets):
    for ds in datasets.values():
        s = ds[0]
        assert s["image"].shape == (3, 512, 512)
        assert s["image"].dtype == torch.float32
        assert 0.0 <= s["image"].min() and s["image"].max() <= 1.0
        assert s["label"].item() in (0.0, 1.0)


def test_positives_per_split(datasets):
    pos = {k: sum(v.labels()) for k, v in datasets.items()}
    print(pos)
    assert pos["test"] == 8
    assert pos["train"] + pos["val"] == 32
    assert all(p > 0 for p in pos.values())


def test_every_fold_has_positives():
    for f in range(5):
        ds = GlaucomaDataset("val", val_fold=f)
        assert len(ds) == 64 and 5 <= sum(ds.labels()) <= 8


def test_label_prevalence_is_plausible(datasets):
    for split, ds in datasets.items():
        frac = sum(ds.labels()) / len(ds)
        assert 0.07 <= frac <= 0.13, f"{split}: {frac:.2f}"


def test_missing_label_raises():
    ds = GlaucomaDataset("val")
    ds.df.loc[0, "label"] = None
    with pytest.raises(ValueError):
        ds[0]


def test_val_test_are_deterministic_and_unaugmented(datasets):
    for split in ("val", "test"):
        ds = datasets[split]
        a, b = ds[0]["image"], ds[0]["image"]
        assert torch.equal(a, b)
        raw = load_image(ds.df.iloc[0]["roi_path"])
        assert torch.equal(a, raw), f"{split} differs from Step 1 preprocessing"


def test_train_is_augmented_and_varies(datasets):
    ds = datasets["train"]
    a, b = ds[0]["image"], ds[0]["image"]
    assert not torch.equal(a, b)
    assert a.min() >= 0.0 and a.max() <= 1.0


def test_dataloader_batch_shapes():
    batch = next(iter(build_dataloaders(batch_size=4)["train"]))
    assert batch["image"].shape == (4, 3, 512, 512)
    assert batch["label"].shape == (4,)
    assert batch["image"].dtype == torch.float32
    assert len(batch["patient_id"]) == 4


def test_train_shuffles_val_does_not():
    loaders = build_dataloaders(batch_size=8)
    assert next(iter(loaders["val"]))["patient_id"] == next(iter(loaders["val"]))["patient_id"]
    assert next(iter(loaders["train"]))["patient_id"] != next(iter(loaders["train"]))["patient_id"]


def test_seed_makes_train_order_reproducible():
    ids1 = next(iter(build_dataloaders(batch_size=8, seed=123)["train"]))["patient_id"]
    ids2 = next(iter(build_dataloaders(batch_size=8, seed=123)["train"]))["patient_id"]
    ids3 = next(iter(build_dataloaders(batch_size=8, seed=999)["train"]))["patient_id"]
    assert ids1 == ids2 and ids1 != ids3
# to test 
# python -m pytest tests/test_dataset.py -v -s
# total 15 tests passed
