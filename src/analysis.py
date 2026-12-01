"""Tables and numbers of the paper, computed from per-image result files (test.csv).

Every function takes lists of per-image rows as written by `main.py evaluate`, so
they work the same on new runs and on the per-image files from the paper's runs.
"""
import numpy as np

from .stats import agreement, holm, paired

METRICS = ("dsc", "iou", "hd95", "asd", "nsd")
LOWER_IS_BETTER = {"hd95", "asd"}


def _col(rows, key):
    return np.array([r[key] for r in rows], float)


def summarize(rows, dataset=None):
    rows = [r for r in rows if dataset is None or r["dataset"] == dataset]
    hd = _col(rows, "hd95")
    out = {"n": len(rows), "n_missing": int(np.isnan(hd).sum())}
    for m in METRICS:
        out[m] = float(np.nanmean(_col(rows, m)))
    out["hd95_median"] = float(np.nanmedian(hd))
    out["over_10mm"] = int((hd > 10).sum())
    return out


def match(rows_a, rows_b):
    """Align two result lists on (dataset, name)."""
    b = {(r["dataset"], r["name"]): r for r in rows_b}
    keys = [(r["dataset"], r["name"]) for r in rows_a if (r["dataset"], r["name"]) in b]
    a = {(r["dataset"], r["name"]): r for r in rows_a}
    return [a[k] for k in keys], [b[k] for k in keys]


def compare(reference, others, metrics=METRICS, dataset=None):
    """Paired tests of the reference against each other model, Holm-corrected over all tests.

    reference: rows; others: {label: rows}. diff = reference - other."""
    tests = []
    for label, rows in others.items():
        a, b = match(reference, rows)
        if dataset:
            a = [r for r in a if r["dataset"] == dataset]
            b = [r for r in b if r["dataset"] == dataset]
        for m in metrics:
            res = paired(_col(a, m), _col(b, m))
            res.update(model=label, metric=m)
            tests.append(res)
    for t, p in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = p
    return tests


def table1(entries, reference_label="FETALFusion"):
    """entries: list of dicts with label, rows, optional rows_tta, params_m, ms. Markdown in the layout of Table I."""
    head = ("| Method | Params (M) | ms/img | DSC | IoU | HD95 | HD95 med. | ASD | NSD | >10 mm | DSC (TTA) | HD95 (TTA) |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for e in entries:
        s = summarize(e["rows"])
        t = summarize(e["rows_tta"]) if e.get("rows_tta") else None
        params = f"{e['params_m']:.1f}" if e.get("params_m") is not None else ""
        ms = f"{e['ms']:.1f}" if e.get("ms") is not None else ""
        name = f"**{e['label']}**" if e["label"] == reference_label else e["label"]
        tta = f"{t['dsc']:.4f} | {t['hd95']:.2f}" if t else " | "
        lines.append(f"| {name} | {params} | {ms} | {s['dsc']:.4f} | {s['iou']:.4f} | {s['hd95']:.2f} | "
                     f"{s['hd95_median']:.2f} | {s['asd']:.2f} | {s['nsd']:.4f} | {s['over_10mm']} | {tta} |")
    return "\n".join(lines)


def run_to_run(run1, run2):
    """Mean +- SD over two training runs of the same model, and the paired test between them."""
    s1, s2 = summarize(run1), summarize(run2)
    out = {}
    for m in METRICS:
        v = np.array([s1[m], s2[m]])
        a, b = match(run1, run2)
        out[m] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "run_difference": float(abs(v[0] - v[1])),
                  "p_between_runs": paired(_col(a, m), _col(b, m))["p"]}
    return out


def ablation(full_runs, variants, metrics=("dsc", "hd95", "nsd"), alpha=0.05):
    """Table II / III logic. full_runs: [rows_run1, rows_run2]; variants: {label: rows}.

    A difference counts when it is significant after Holm correction across the
    variants against each run, and larger than the difference between the runs.
    The paper corrects across all seven variants (four of Table II, three other
    schedules of Table III), so pass them together."""
    r2r = run_to_run(*full_runs)
    out = {"full": r2r, "variants": {}}
    tests = {}
    for k, run in enumerate(full_runs):
        for m in metrics:
            res = []
            for label, rows in variants.items():
                a, b = match(rows, run)
                res.append(paired(_col(a, m), _col(b, m)))
            for label, r, p in zip(variants, res, holm([r["p"] for r in res])):
                tests[(label, m, k)] = dict(r, p_holm=p)
    runs = range(len(full_runs))
    for label, rows in variants.items():
        s = summarize(rows)
        out["variants"][label] = {}
        for m in metrics:
            delta = s[m] - r2r[m]["mean"]
            t = [tests[(label, m, k)] for k in runs]
            counts = all(x["p_holm"] < alpha for x in t) and abs(delta) > r2r[m]["run_difference"]
            out["variants"][label][m] = {
                "value": s[m], "delta": float(delta), "counts": bool(counts),
                "p": [x["p"] for x in t], "p_holm": [x["p_holm"] for x in t],
                "diff_vs_run": [x["diff"] for x in t], "ci_vs_run": [[x["ci_low"], x["ci_high"]] for x in t]}
    return out


def domain_tests(full_runs, rows, metrics=("dsc", "hd95", "nsd"), domains=("hc18", "psfhs")):
    """One variant against each full-model run, per acquisition type: paired difference,
    bootstrap 95% CI and Wilcoxon p, Holm-corrected over the domain x metric tests
    (six for two domains and three metrics, as for the shared gate in Section III-E)."""
    out = []
    for k, run in enumerate(full_runs):
        res = []
        for d in domains:
            a, b = match([r for r in rows if r["dataset"] == d], [r for r in run if r["dataset"] == d])
            for m in metrics:
                res.append(dict(paired(_col(a, m), _col(b, m)), run=k, dataset=d, metric=m))
        for r, p in zip(res, holm([r["p"] for r in res])):
            r["p_holm"] = p
        out += res
    return out


def ablation_markdown(result, metrics=("dsc", "hd95", "nsd")):
    head = "| Variant | " + " | ".join(f"{m.upper()} | Δ" for m in metrics) + " |"
    lines = [head, "|---|" + "---|---|" * len(metrics)]
    full = result["full"]
    lines.append("| Full model (2 runs) | " + " | ".join(
        f"{full[m]['mean']:.4f} | ±{full[m]['sd']:.4f}" if m != "hd95" else f"{full[m]['mean']:.3f} | ±{full[m]['sd']:.3f}"
        for m in metrics) + " |")
    for label, res in result["variants"].items():
        cells = []
        for m in metrics:
            r = res[m]
            fmt = "{:.3f}" if m == "hd95" else "{:.4f}"
            d = ("{:+.3f}" if m == "hd95" else "{:+.4f}").format(r["delta"])
            cells.append(f"{fmt.format(r['value'])} | {'**' + d + '**' if r['counts'] else d}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def hc_agreement(rows):
    """HC-18 test images: predicted HC against the reference HC, and the ground-truth ellipse for scale."""
    rows = [r for r in rows if r["dataset"] == "hc18"]
    res = agreement(_col(rows, "hc_pred_mm"), _col(rows, "hc_ref_mm"))
    gt = _col(rows, "hc_gt_mm") - _col(rows, "hc_ref_mm")
    res["gt_ellipse_mae"] = float(np.nanmean(np.abs(gt)))
    res["gt_ellipse_max_error"] = float(np.nanmax(np.abs(gt)))
    return res


def error_analysis(rows, percentile=5):
    """Where the largest boundary errors are (Section III-G)."""
    hc = [r for r in rows if r["dataset"] == "hc18"]
    ref = _col(hc, "hc_ref_mm")
    cut = float(np.percentile(ref, percentile))
    small = [r for r in hc if r["hc_ref_mm"] < cut]
    rest = [r for r in hc if r["hc_ref_mm"] >= cut]
    worst = sorted(hc, key=lambda r: -np.nan_to_num(r["hd95"], nan=np.inf))[:3]
    ranked = sorted(rows, key=lambda r: r["dsc"])
    bottom = ranked[: max(1, round(0.1 * len(rows)))]
    return {
        "hc_cut_mm": cut,
        "n_small": len(small),
        "hd95_small": float(np.nanmean(_col(small, "hd95"))) if small else float("nan"),
        "hd95_rest": float(np.nanmean(_col(rest, "hd95"))) if rest else float("nan"),
        "worst_hc18": [{"name": r["name"], "hd95": r["hd95"], "hc_ref_mm": r["hc_ref_mm"],
                        "area_ratio": r["pred_area"] / r["gt_area"] if r["gt_area"] else float("nan")} for r in worst],
        "bottom_decile_by_dsc": {d: sum(r["dataset"] == d for r in bottom) for d in ("hc18", "psfhs")},
        "bottom_decile_size": len(bottom),
    }
