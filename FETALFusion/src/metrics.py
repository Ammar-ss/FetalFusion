"""Per-image metrics at native resolution (paper, Section III-A).

DSC and IoU on the binary masks. HD95, ASD and NSD from the mask surfaces:
surface pixels are found by binary erosion, and the distance from each surface
pixel of one mask to the other mask's surface comes from an exact Euclidean
distance transform in mm (no subsampling).

    HD95  95th percentile of the distances of both surfaces pooled together
    ASD   mean of the two directed mean surface distances
    NSD   share of surface pixels (both masks) within 1.5 mm of the other surface

Head circumference: an ellipse is fitted to the outline of the largest predicted
region and its perimeter (Ramanujan's approximation) is converted to mm.
"""
import math

import cv2
import numpy as np
from scipy import ndimage

NSD_TOLERANCE_MM = 1.5


def surface(mask):
    mask = mask.astype(bool)
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def surface_distances(pred, gt, spacing):
    sp, sg = surface(pred), surface(gt)
    if not sp.any() or not sg.any():
        return None, None
    sampling = (spacing, spacing)
    d_pred = ndimage.distance_transform_edt(~sg, sampling=sampling)[sp]   # pred surface -> gt surface
    d_gt = ndimage.distance_transform_edt(~sp, sampling=sampling)[sg]     # gt surface -> pred surface
    return d_pred, d_gt


def segmentation_metrics(pred, gt, spacing, tolerance=NSD_TOLERANCE_MM):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    union = total - inter
    out = {"dsc": 2 * inter / total if total else float("nan"),
           "iou": inter / union if union else float("nan")}
    d_pred, d_gt = surface_distances(pred, gt, spacing)
    if d_pred is None:
        out.update(hd95=float("nan"), asd=float("nan"), nsd=float("nan"))
    else:
        both = np.concatenate([d_pred, d_gt])
        out.update(hd95=float(np.percentile(both, 95)),
                   asd=float((d_pred.mean() + d_gt.mean()) / 2),
                   nsd=float(((d_pred <= tolerance).sum() + (d_gt <= tolerance).sum()) / len(both)))
    return out


def ellipse_perimeter(a, b):
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def head_circumference(mask, spacing):
    """HC in mm from an ellipse fitted to the largest region's outline; nan if there is no region."""
    m = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return float("nan")
    largest = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    contours, _ = cv2.findContours(largest, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(contours, key=len)
    if len(pts) < 5:
        return float("nan")
    (_, _), (d1, d2), _ = cv2.fitEllipse(pts.astype(np.float32))
    return ellipse_perimeter(d1 / 2, d2 / 2) * spacing


def image_row(pred, gt, spacing, meta):
    """Everything recorded for one test image."""
    row = {"dataset": meta["dataset"], "name": meta["name"]}
    row.update(segmentation_metrics(pred, gt, spacing))
    row["pred_area"] = int(pred.sum())
    row["gt_area"] = int(gt.sum())
    if meta["dataset"] == "hc18":
        row["hc_pred_mm"] = head_circumference(pred, spacing)
        row["hc_gt_mm"] = head_circumference(gt, spacing)      # same fit on the ground-truth mask
        row["hc_ref_mm"] = meta["hc_ref_mm"]
    else:
        row["hc_pred_mm"] = row["hc_gt_mm"] = row["hc_ref_mm"] = float("nan")
    return row
