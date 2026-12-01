"""PyTorch dataset over the prepared HC-18 + PSFHS folder.

Every item is a dict: image (1, 256, 256) in [0, 1], mask (1, 256, 256) in {0, 1},
domain (0 = HC-18 transabdominal, 1 = PSFHS transperineal) and index. Images are
resized to 256 x 256 (bilinear) and masks with nearest neighbour. Metrics are not
computed on these resized masks: `native(i)` returns the mask at its original
size with its pixel spacing, and predictions are resampled to that size first.

Training augmentation (paper, Section III-A): horizontal and vertical flips,
rotation within +-20 degrees, elastic deformation (alpha 120, sigma 10),
brightness and contrast jitter, Gaussian blur and sharpness adjustment.
"""
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from scipy import ndimage
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode

from .prepare import read_mha_uint8, read_meta
from .splits import read_splits

DOMAIN_ID = {"hc18": 0, "psfhs": 1}


def _elastic(image, mask, alpha=120, sigma=10):
    rng = np.random.default_rng(random.getrandbits(32))
    img, msk = np.asarray(image, np.float32), np.asarray(mask, np.float32)
    shape = img.shape
    dx = ndimage.gaussian_filter(rng.standard_normal(shape), sigma) * alpha
    dy = ndimage.gaussian_filter(rng.standard_normal(shape), sigma) * alpha
    xi, yi = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    ix = np.clip(xi + dx, 0, shape[1] - 1).ravel()
    iy = np.clip(yi + dy, 0, shape[0] - 1).ravel()
    img = ndimage.map_coordinates(img, [iy, ix], order=1).reshape(shape)
    msk = ndimage.map_coordinates(msk, [iy, ix], order=0).reshape(shape)
    return Image.fromarray(img.astype(np.uint8)), Image.fromarray(msk.astype(np.uint8))


def augment(image, mask):
    """The training augmentation pipeline, applied to a 256 x 256 image and mask (PIL)."""
    if random.random() > 0.5:
        image, mask = TF.hflip(image), TF.hflip(mask)
    if random.random() > 0.5:
        image, mask = TF.vflip(image), TF.vflip(mask)
    angle = random.uniform(-20, 20)
    image = TF.rotate(image, angle)
    mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
    if random.random() > 0.6:
        image, mask = _elastic(image, mask, alpha=120, sigma=10)
    if random.random() > 0.4:
        image = TF.adjust_brightness(image, random.uniform(0.7, 1.3))
    if random.random() > 0.4:
        image = TF.adjust_contrast(image, random.uniform(0.7, 1.3))
    if random.random() > 0.7:
        image = TF.adjust_sharpness(image, random.uniform(0.5, 2.0))
    if random.random() > 0.4:
        image = TF.gaussian_blur(image, kernel_size=random.choice([3, 5]))
    return image, mask


def load_image(path):
    """Any ultrasound image as a 2D uint8 array: PNG, JPEG and other formats OpenCV reads, or
    MetaImage (.mha / .mhd, min-max scaled as for PSFHS)."""
    path = Path(path)
    if path.suffix.lower() in (".mha", ".mhd"):
        return read_mha_uint8(path)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    return img


def to_input(image, size=256):
    """2D uint8 image -> (1, 1, size, size) tensor in [0, 1], resized exactly as during training."""
    return TF.to_tensor(TF.resize(Image.fromarray(image).convert("L"), [size, size]))[None]


class FetalHeadDataset(Dataset):
    def __init__(self, prepared_root, splits_path, split, size=256, augment=False, datasets=("hc18", "psfhs")):
        self.root = Path(prepared_root)
        splits = read_splits(splits_path)
        self.items = [r for r in read_meta(self.root / "meta.csv")
                      if r["dataset"] in datasets and splits.get((r["dataset"], r["name"])) == split]
        if not self.items:
            raise ValueError(f"no images in split '{split}' (check {splits_path} and {self.root / 'meta.csv'})")
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        image = Image.open(self.root / r["image"]).convert("L")
        mask = Image.open(self.root / r["mask"]).convert("L")
        image = TF.resize(image, [self.size, self.size])
        mask = TF.resize(mask, [self.size, self.size], interpolation=InterpolationMode.NEAREST)
        if self.augment:
            image, mask = augment(image, mask)
        return {"image": TF.to_tensor(image), "mask": (TF.to_tensor(mask) > 0.5).float(),
                "domain": torch.tensor(DOMAIN_ID[r["dataset"]], dtype=torch.long), "index": i}

    def native(self, i):
        """(mask at original size as uint8 {0,1}, pixel spacing in mm, meta row)"""
        r = self.items[i]
        mask = (cv2.imread(str(self.root / r["mask"]), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        return mask, r["spacing_mm"], r

    def domains(self):
        return [r["dataset"] for r in self.items]
