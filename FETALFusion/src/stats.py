"""Statistics used in the paper.

Paired comparisons (Section III-A): Wilcoxon signed-rank test on matched images,
Holm correction across comparisons, bootstrap 95% interval of the mean paired
difference. HC agreement (Section III-H): Pearson r, ICC(2,1) (Shrout and Fleiss,
two-way random effects, absolute agreement, single measures), Bland-Altman bias
and 95% limits of agreement, mean absolute error.
"""
import numpy as np
from scipy import stats


def paired(a, b):
    """a, b: matched per-image values. Mean difference (a - b), bootstrap 95% CI and Wilcoxon p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    lo, hi = bootstrap_ci(d)
    p = stats.wilcoxon(a[ok], b[ok]).pvalue if np.any(d != 0) else 1.0
    return {"n": int(ok.sum()), "mean_a": float(a[ok].mean()), "mean_b": float(b[ok].mean()),
            "diff": float(d.mean()), "ci_low": lo, "ci_high": hi, "p": float(p)}


def bootstrap_ci(d, n_boot=10000, seed=0, level=0.95):
    d = np.asarray(d, float)
    if len(d) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, 1 - (1 - level) / 2))


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def icc_2_1(data):
    """ICC(2,1) of an (n targets x k raters) array, e.g. columns = predicted and reference HC."""
    data = np.asarray(data, float)
    data = data[~np.isnan(data).any(1)]
    n, k = data.shape
    grand = data.mean()
    msr = k * ((data.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((data.mean(0) - grand) ** 2).sum() / (k - 1)
    sse = ((data - data.mean(1, keepdims=True) - data.mean(0, keepdims=True) + grand) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def agreement(pred, ref):
    """HC agreement between predicted and reference values (mm)."""
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    ok = ~(np.isnan(pred) | np.isnan(ref))
    p, r = pred[ok], ref[ok]
    d = p - r
    sd = d.std(ddof=1)
    return {"n": int(ok.sum()), "n_missing": int((~ok).sum()), "pearson_r": float(stats.pearsonr(p, r)[0]),
            "icc_2_1": icc_2_1(np.column_stack([p, r])), "bias": float(d.mean()), "loa_low": float(d.mean() - 1.96 * sd),
            "loa_high": float(d.mean() + 1.96 * sd), "mae": float(np.abs(d).mean()),
            "within_5mm": float((np.abs(d) <= 5).mean())}
