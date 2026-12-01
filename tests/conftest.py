"""Small fake versions of the raw HC-18 and PSFHS downloads, same layout as the real ones."""
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault("FETALFUSION_SSM", "torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def ellipse_perimeter(a, b):
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def make_raw(root, n_hc=20, n_ps=20, hc_size=(200, 136), seed=0):
    """HC-18: grey images with a bright ring, outline annotations (one with a gap), csv.
    PSFHS: .mha images and three-class label maps (2 = head)."""
    import SimpleITK as sitk

    rng = np.random.default_rng(seed)
    root = Path(root)
    hc = root / "hc18" / "training_set"
    hc.mkdir(parents=True, exist_ok=True)
    w, h = hc_size
    lines = ["filename,pixel size(mm),head circumference (mm)"]
    for i in range(n_hc):
        cx, cy = int(rng.integers(80, 120)), int(rng.integers(55, 80))
        a, b = int(rng.integers(35, 55)), int(rng.integers(25, 40))
        ang = float(rng.uniform(0, 180))
        img = (rng.random((h, w)) * 50).astype(np.uint8)
        cv2.ellipse(img, ((cx, cy), (2 * a, 2 * b), ang), 210, thickness=4)
        ann = np.zeros((h, w), np.uint8)
        cv2.ellipse(ann, ((cx, cy), (2 * a, 2 * b), ang), 255, thickness=1)
        if i == 0:                          # a small gap that needs one dilation step to close
            ys, xs = np.nonzero(ann)
            ann[ys[0], xs[0]] = 0
        name = f"{i:03d}_HC.png"
        cv2.imwrite(str(hc / name), img)
        cv2.imwrite(str(hc / name.replace(".png", "_Annotation.png")), ann)
        spacing = 0.15
        lines.append(f"{name},{spacing},{ellipse_perimeter(a, b) * spacing:.2f}")
    (root / "hc18" / "training_set_pixel_size_and_HC.csv").write_text("\n".join(lines) + "\n")

    ps = root / "psfhs" / "PSFHS"
    (ps / "image_mha").mkdir(parents=True, exist_ok=True)
    (ps / "label_mha").mkdir(parents=True, exist_ok=True)
    for i in range(n_ps):
        img = (rng.random((3, 64, 64)) * 60).astype(np.uint8)
        lbl = np.zeros((64, 64), np.uint8)
        cx, cy, r = int(rng.integers(24, 40)), int(rng.integers(24, 40)), int(rng.integers(10, 18))
        cv2.circle(lbl, (cx, cy), r, 2, -1)
        cv2.rectangle(lbl, (2, 50), (12, 60), 1, -1)
        img[:, lbl == 2] = 180
        sitk.WriteImage(sitk.GetImageFromArray(img), str(ps / "image_mha" / f"{i:05d}.mha"))
        sitk.WriteImage(sitk.GetImageFromArray(lbl), str(ps / "label_mha" / f"{i:05d}.mha"))
    return root


@pytest.fixture(scope="session")
def raw(tmp_path_factory):
    return make_raw(tmp_path_factory.mktemp("raw"))
