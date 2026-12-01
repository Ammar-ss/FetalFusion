import math

import cv2
import numpy as np
import pytest
import torch

from src.losses import FocalDiceLoss, landmark_targets
from src.metrics import ellipse_perimeter, head_circumference, segmentation_metrics


def disc(shape, cy, cx, r):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2


def test_perfect_prediction():
    m = disc((100, 100), 50, 50, 20)
    s = segmentation_metrics(m, m, 0.2)
    assert s["dsc"] == 1 and s["iou"] == 1 and s["hd95"] == 0 and s["asd"] == 0 and s["nsd"] == 1


def test_shifted_disc_distances_scale_with_spacing():
    a, b = disc((120, 120), 60, 60, 25), disc((120, 120), 60, 64, 25)
    s1 = segmentation_metrics(a, b, 1.0)
    s2 = segmentation_metrics(a, b, 0.25)
    assert 3.0 <= s1["hd95"] <= 4.5 and 0 < s1["asd"] < s1["hd95"]
    assert math.isclose(s2["hd95"], s1["hd95"] * 0.25) and math.isclose(s2["asd"], s1["asd"] * 0.25)
    assert s2["nsd"] > s1["nsd"]          # 1.5 mm covers more of a 1 mm shift than of a 4 mm one


def test_empty_prediction():
    s = segmentation_metrics(np.zeros((50, 50), bool), disc((50, 50), 25, 25, 10), 0.2)
    assert s["dsc"] == 0 and math.isnan(s["hd95"])


def test_head_circumference_of_an_ellipse():
    m = np.zeros((540, 800), np.uint8)
    cv2.ellipse(m, ((400, 270), (500, 340), 25), 1, -1)
    hc = head_circumference(m, 0.12)
    ref = ellipse_perimeter(250, 170) * 0.12
    assert abs(hc - ref) / ref < 0.01


def test_landmark_targets_are_the_extrema():
    m = torch.zeros(1, 1, 10, 20)
    m[0, 0, 2:7, 5:15] = 1
    t = landmark_targets(m)[0].tolist()
    # (y, x) of top, bottom, left, right; ties go to the first pixel in row-major order
    assert t == pytest.approx([2 / 10, 5 / 20, 6 / 10, 5 / 20, 2 / 10, 5 / 20, 2 / 10, 14 / 20])


def test_focal_dice_loss_prefers_the_right_answer():
    target = torch.zeros(1, 1, 8, 8)
    target[..., 2:6, 2:6] = 1
    crit = FocalDiceLoss()
    good, bad = crit(target * 20 - 10, target), crit(-(target * 20 - 10), target)
    assert good < bad
