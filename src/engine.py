"""Training and evaluation.

Training (paper, Section III-A), the same for every model: AdamW (learning rate
and weight decay 1e-4), 5-epoch linear warm-up then cosine decay, gradient
clipping at norm 1.0, batch size 16, full precision, up to 50 epochs with early
stopping (patience 12). After every epoch the validation split is scored through
the label-free path (no domain label) and the checkpoint with the best mean
validation Dice is kept.

Evaluation: each test image is predicted at 256 x 256, the probability map is
resampled (bilinear) to the image's original size, thresholded at 0.5 and scored
there with its own pixel spacing. Options: four-view flip test-time augmentation
(identity, horizontal, vertical, both; probabilities averaged) and, for
FETALFusion, routing with the true domain label instead of averaged gates.
"""
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .losses import FocalDiceLoss, total_loss
from .metrics import image_row

FLIPS = ((), (3,), (2,), (2, 3))


def lr_factor(epoch, epochs, warmup):
    if epoch < warmup:
        return (epoch + 1) / warmup
    t = (epoch - warmup) / max(1, epochs - warmup)
    return max(1e-3, 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def predict(model, image, domain=None, tta=False):
    """Probabilities (b, 1, h, w) for a batch of 256 x 256 images."""
    if not tta:
        return torch.sigmoid(model(image, domain)["seg"])
    probs = [torch.sigmoid(model(image.flip(d) if d else image, domain)["seg"]) for d in FLIPS]
    return torch.stack([p.flip(d) if d else p for p, d in zip(probs, FLIPS)]).mean(0)


@torch.no_grad()
def validation_dice(model, loader, device):
    """Mean Dice per image at 256 x 256, label-free path."""
    model.eval()
    scores = []
    for batch in loader:
        pred = predict(model, batch["image"].to(device)) > 0.5
        gt = batch["mask"].to(device) > 0.5
        inter = (pred & gt).flatten(1).sum(1).float()
        total = (pred.flatten(1).sum(1) + gt.flatten(1).sum(1)).float()
        scores.append(torch.where(total > 0, 2 * inter / total.clamp(min=1), torch.ones_like(total)).cpu())
    return torch.cat(scores).mean().item()


def train(model, train_set, val_set, cfg, device, out_dir, log=print):
    t = cfg["train"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator()
    g.manual_seed(int(t["seed"]))
    train_loader = DataLoader(train_set, batch_size=int(t["batch_size"]), shuffle=True,
                              num_workers=int(t["num_workers"]), generator=g, worker_init_fn=_seed_worker,
                              pin_memory=device.type == "cuda", persistent_workers=int(t["num_workers"]) > 0)
    val_loader = DataLoader(val_set, batch_size=int(t["batch_size"]), shuffle=False,
                            num_workers=int(t["num_workers"]), pin_memory=device.type == "cuda")
    criterion = FocalDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))
    epochs, warmup, patience = int(t["epochs"]), int(t["warmup_epochs"]), int(t["patience"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: lr_factor(e, epochs, warmup))

    best, best_epoch, waited, history = -1.0, 0, 0, []
    log_path = out_dir / "train_log.csv"
    with open(log_path, "w") as f:
        f.write("epoch,lr,train_loss,train_seg_loss,val_dice,seconds\n")
    start = time.time()
    for epoch in range(epochs):
        model.train()
        t0, lr = time.time(), optimizer.param_groups[0]["lr"]
        losses, seg_losses = [], []
        for batch in train_loader:
            image, mask = batch["image"].to(device), batch["mask"].to(device)
            loss, seg = total_loss(model(image, batch["domain"].to(device)), mask, criterion)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(t["clip_norm"]))
            optimizer.step()
            losses.append(loss.item())
            seg_losses.append(seg)
        scheduler.step()
        dice = validation_dice(model, val_loader, device)
        secs = time.time() - t0
        history.append({"epoch": epoch + 1, "lr": lr, "train_loss": float(np.mean(losses)),
                        "train_seg_loss": float(np.mean(seg_losses)), "val_dice": dice, "seconds": secs})
        with open(log_path, "a") as f:
            h = history[-1]
            f.write(f"{h['epoch']},{lr:.3e},{h['train_loss']:.5f},{h['train_seg_loss']:.5f},{dice:.5f},{secs:.1f}\n")
        if dice > best:
            best, best_epoch, waited = dice, epoch + 1, 0
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_dice": dice}, out_dir / "best.pt")
            mark = "  best"
        else:
            waited += 1
            mark = ""
        log(f"epoch {epoch + 1}/{epochs}  lr {lr:.2e}  loss {h['train_loss']:.4f}  val Dice {dice:.4f}  ({secs:.0f} s){mark}")
        if waited >= patience:
            log(f"early stop: no better validation Dice for {patience} epochs (best {best:.4f} at epoch {best_epoch})")
            break
    return {"best_val_dice": best, "best_epoch": best_epoch, "epochs_run": len(history),
            "train_minutes": (time.time() - start) / 60, "history": history}


def _seed_worker(worker_id):
    import random
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


@torch.no_grad()
def evaluate(model, dataset, device, tta=False, oracle=False, batch_size=16):
    """One row per image (see metrics.image_row). oracle=True routes FETALFusion's gates with the true domain."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    rows = []
    for batch in loader:
        domain = batch["domain"].to(device) if oracle else None
        probs = predict(model, batch["image"].to(device), domain, tta)
        for p, idx in zip(probs, batch["index"].tolist()):
            gt, spacing, meta = dataset.native(idx)
            p_native = F.interpolate(p[None], size=gt.shape, mode="bilinear", align_corners=False)[0, 0]
            pred = (p_native > 0.5).cpu().numpy().astype(np.uint8)
            rows.append(image_row(pred, gt, spacing, meta))
    return rows


def write_rows(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in list(r):
            if k not in ("dataset", "name"):
                r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
    return rows
