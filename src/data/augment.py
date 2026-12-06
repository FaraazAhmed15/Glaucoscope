# src/data/augment.py  (core part)
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


class TrainAugment:
    """Applied to a float32 [3,H,W] tensor in [0,1]. Training only."""

    def __init__(self, flip_p=0.5, max_angle=15.0,
                 brightness=(0.85, 1.15), contrast=(0.85, 1.15)):
        self.flip_p = flip_p
        self.max_angle = max_angle
        self.brightness = brightness
        self.contrast = contrast

    def sample_params(self):
        flip = torch.rand(1).item() < self.flip_p
        angle = (torch.rand(1).item() * 2 - 1) * self.max_angle   # uniform in [-15, 15]
        b = self.brightness[0] + torch.rand(1).item() * (self.brightness[1] - self.brightness[0])
        c = self.contrast[0] + torch.rand(1).item() * (self.contrast[1] - self.contrast[0])
        return {"flip": flip, "angle": angle, "brightness": b, "contrast": c}

    def __call__(self, img, return_params=False):
        p = self.sample_params()
        if p["flip"]:
            img = TF.hflip(img)
        img = TF.rotate(img, p["angle"], interpolation=InterpolationMode.BILINEAR, fill=[0.0])
        img = TF.adjust_brightness(img, p["brightness"])
        img = TF.adjust_contrast(img, p["contrast"])
        img = img.clamp(0.0, 1.0)            # keeps values inside [0, 1]
        return (img, p) if return_params else img


def get_transform(split):
    """Train gets augmentation. Val/test get nothing (Step 1 preprocessing only)."""
    return TrainAugment() if split == "train" else (lambda x: x)