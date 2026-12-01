"""Figures: Fig. 2a (HD95 distribution), Fig. 2b (HD95 against reference HC), Bland-Altman,
training curves and prediction overlays."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
STYLES = [("#0072B2", "-"), ("#E69F00", "--"), ("#555555", ":"), ("#009E73", "-."), ("#CC79A7", "-")]


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


MM_TICKS = [0.5, 1, 2, 5, 10, 20, 50]


def _mm_log_axis(axis):
    """Log axis labelled 0.5, 1, 2, 5, 10, 20, 50 mm, without minor-tick labels."""
    axis.set_major_locator(matplotlib.ticker.FixedLocator(MM_TICKS))
    axis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}" for t in MM_TICKS]))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def hd95_cdf(runs, path):
    """Fig. 2a: cumulative distribution of per-image HD95 (empirical step function). runs: {label: rows}."""
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for (label, rows), (color, ls) in zip(runs.items(), STYLES):
        v = np.sort(np.array([r["hd95"] for r in rows], float))
        v = v[~np.isnan(v)]
        frac = np.arange(len(v) + 1) / len(v)
        ax.plot(np.r_[v[0], v], frac, color=color, ls=ls, lw=1.6, label=label, drawstyle="steps-post")
    ax.set_xscale("log")
    _mm_log_axis(ax.xaxis)
    ax.axvline(10, color="0.3", lw=0.8, ls=":")
    ax.text(10.6, 0.5, "10 mm", fontsize=7, color="0.3")
    ax.set(xlabel="HD95 (mm)", ylabel="Fraction of test images", ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    _save(fig, path)


def hd95_vs_hc(runs, path, percentile=5):
    """Fig. 2b: HD95 against reference HC on the HC-18 test images; first run filled, second hollow.
    The shaded band marks heads below the 5th percentile of reference HC."""
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    cut = None
    for i, ((label, rows), (color, _)) in enumerate(zip(runs.items(), STYLES)):
        hc = [r for r in rows if r["dataset"] == "hc18"]
        x = np.array([r["hc_ref_mm"] for r in hc], float)
        y = np.array([r["hd95"] for r in hc], float)
        cut = np.percentile(x, percentile) if cut is None else cut
        ax.scatter(x, y, s=10, color=color if i == 0 else "none", edgecolors=color, lw=0.8, label=label)
    if cut is not None:
        left = ax.get_xlim()[0]
        ax.axvspan(left, cut, color="0.85", zorder=0, lw=0)
        ax.set_xlim(left=left)
    ax.set_yscale("log")
    _mm_log_axis(ax.yaxis)
    ax.set(xlabel="Reference HC (mm)", ylabel="HD95 (mm)")
    ax.legend(frameon=False, fontsize=7)
    _save(fig, path)


def bland_altman(rows, path):
    hc = [r for r in rows if r["dataset"] == "hc18"]
    p = np.array([r["hc_pred_mm"] for r in hc], float)
    ref = np.array([r["hc_ref_mm"] for r in hc], float)
    ok = ~(np.isnan(p) | np.isnan(ref))
    mean, diff = (p[ok] + ref[ok]) / 2, p[ok] - ref[ok]
    bias, sd = diff.mean(), diff.std(ddof=1)
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.scatter(mean, diff, s=8, color="#0072B2")
    for v, ls in ((bias, "-"), (bias - 1.96 * sd, "--"), (bias + 1.96 * sd, "--")):
        ax.axhline(v, color="0.3", lw=0.9, ls=ls)
    ax.set(xlabel="Mean of predicted and reference HC (mm)", ylabel="Predicted - reference (mm)")
    _save(fig, path)


def training_curves(history, path):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    axes[0].plot(ep, [h["train_loss"] for h in history], color="#0072B2")
    axes[0].set(xlabel="epoch", ylabel="training loss")
    axes[1].plot(ep, [h["val_dice"] for h in history], color="#D55E00")
    axes[1].set(xlabel="epoch", ylabel="validation Dice")
    _save(fig, path)


def _edge(mask):
    m = mask > 0
    return m & ~ndimage.binary_erosion(m, iterations=2, border_value=1)


def overlays(examples, path):
    """examples: list of (title, image 2D [0,1], gt mask, predicted mask) at native size."""
    n = len(examples)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.4), squeeze=False)
    for ax, (title, img, gt, pred) in zip(axes[0], examples):
        rgb = np.repeat(img[..., None], 3, axis=2)
        rgb[_edge(gt)] = (0.84, 0.37, 0.0)
        rgb[_edge(pred)] = (0.94, 0.89, 0.26)
        ax.imshow(rgb)
        ax.set_title(title, fontsize=7)
        ax.axis("off")
    handles = [plt.Line2D([], [], color=(0.84, 0.37, 0.0), lw=3, label="ground truth"),
               plt.Line2D([], [], color=(0.94, 0.89, 0.26), lw=3, label="prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7)
    _save(fig, path)
