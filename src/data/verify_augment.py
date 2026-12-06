import sys
import torch
import numpy as np
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.utils import make_grid, save_image
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from augment import TrainAugment, get_transform


def load(path):
    img = Image.open(path).convert("RGB")
    return TF.pil_to_tensor(img).float() / 255.0     # same as Step 1


def main(image_path):
    img = load(image_path)
    aug = TrainAugment()
    torch.manual_seed(42)

    # 1. Flip rate
    flips = [aug.sample_params()["flip"] for _ in range(2000)]
    rate = np.mean(flips)
    print(f"Flip rate: {rate:.3f}")
    assert 0.45 <= rate <= 0.55, "flip rate off"

    # 2. Rotation range (both signs, close to +/-15)
    angles = [aug.sample_params()["angle"] for _ in range(2000)]
    print(f"Angle min/max: {min(angles):.2f} / {max(angles):.2f}")
    assert min(angles) < -14 and max(angles) > 14
    assert min(angles) >= -15 and max(angles) <= 15

    # 3. Pixel range + shape + dtype over many samples
    lo, hi = 1.0, 0.0
    for _ in range(200):
        out = aug(img)
        lo, hi = min(lo, out.min().item()), max(hi, out.max().item())
        assert out.shape == (3, 512, 512) and out.dtype == torch.float32
    print(f"Pixel range over 200 samples: ({lo:.3f}, {hi:.3f})")
    assert lo >= 0.0 and hi <= 1.0

    # 4. Train-only: val/test must be untouched
    for split in ("val", "test"):
        t = get_transform(split)
        assert torch.equal(t(img), img), f"{split} is being modified!"
    assert not isinstance(get_transform("train"), type(lambda x: x))
    print("Train-only check: PASS")

    # 5. Variation: two calls without reseeding must differ
    a, b = aug(img), aug(img)
    assert not torch.equal(a, b), "augmentations identical, seed stuck?"
    print("Variation check: PASS")

    # 5b. Reproducibility: same seed gives same output
    torch.manual_seed(7); x1 = aug(img)
    torch.manual_seed(7); x2 = aug(img)
    assert torch.equal(x1, x2)
    print("Reproducibility check: PASS")

    # Visual grid
    Path("outputs").mkdir(exist_ok=True)
    stem = Path(image_path).stem
    grid = make_grid([img] + [aug(img) for _ in range(9)], nrow=5, padding=4)
    save_image(grid, f"outputs/aug_preview_{stem}.png")
    print(f"Saved outputs/aug_preview_{stem}.png")

    print("\nAUGMENTATION VERIFICATION: PASS")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        import pandas as pd
        df = pd.read_parquet("data/processed/disc_roi/roi_manifest.parquet")
        row = df[df["split"] == "train"].iloc[0]
        print("Using:", row["roi_path"])
        main(row["roi_path"])