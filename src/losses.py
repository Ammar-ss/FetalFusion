"""Training objective (paper, Eq. 5):

    L = L_seg + 0.4 L_aux(stage 4) + 0.2 L_aux(stage 3) + 0.05 L_lm
    L_seg = 0.5 L_focal + 0.5 L_dice

Focal loss with gamma = 2, alpha = 0.25 and label smoothing 0.05; soft Dice over
the batch. The auxiliary terms use the same composite on the deep-supervision
outputs. L_lm is the mean squared error on the four boundary extrema of the mask
(topmost, bottommost, leftmost, rightmost pixel, as (y, x) normalised to [0, 1]).

Models without auxiliary or landmark outputs are trained with L_seg plus
whatever deep supervision they define.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LANDMARK_WEIGHT = 0.05


class FocalDiceLoss(nn.Module):
    def __init__(self, focal_weight=0.5, gamma=2.0, alpha=0.25, label_smooth=0.05, smooth=1e-6):
        super().__init__()
        self.focal_weight, self.gamma, self.alpha = focal_weight, gamma, alpha
        self.label_smooth, self.smooth = label_smooth, smooth

    def forward(self, logits, target):
        t = target * (1 - self.label_smooth) + 0.5 * self.label_smooth
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        prob = torch.sigmoid(logits)
        p_t = prob * t + (1 - prob) * (1 - t)
        a_t = self.alpha * t + (1 - self.alpha) * (1 - t)
        focal = (a_t * (1 - p_t) ** self.gamma * bce).mean()
        p, g = prob.reshape(-1), target.reshape(-1)
        dice = 1 - (2 * (p * g).sum() + self.smooth) / (p.sum() + g.sum() + self.smooth)
        return self.focal_weight * focal + (1 - self.focal_weight) * dice


def landmark_targets(mask):
    """(b, 1, h, w) mask -> (b, 8): (y, x) of the top, bottom, left and right extreme pixels, / (h, w)."""
    b, _, h, w = mask.shape
    m = (mask.detach().cpu().numpy() > 0.5)[:, 0]
    out = np.zeros((b, 8), np.float32)
    for i in range(b):
        ys, xs = np.nonzero(m[i])
        if len(ys) == 0:
            continue
        pts = [(ys[ys.argmin()], xs[ys.argmin()]), (ys[ys.argmax()], xs[ys.argmax()]),
               (ys[xs.argmin()], xs[xs.argmin()]), (ys[xs.argmax()], xs[xs.argmax()])]
        for j, (y, x) in enumerate(pts):
            out[i, 2 * j], out[i, 2 * j + 1] = y / h, x / w
    return torch.from_numpy(out).to(mask.device)


def total_loss(outputs, mask, criterion):
    """Returns (total loss, segmentation loss as float)."""
    seg = criterion(outputs["seg"], mask)
    loss = seg
    for weight, aux in outputs.get("aux", []):
        loss = loss + weight * criterion(aux, mask)
    if "landmarks" in outputs:
        loss = loss + LANDMARK_WEIGHT * F.mse_loss(outputs["landmarks"], landmark_targets(mask))
    return loss, seg.item()
