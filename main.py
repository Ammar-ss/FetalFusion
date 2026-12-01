"""FETALFusion: resolution-aware state-space modelling for multi-domain fetal head segmentation.

    python main.py download                        HC-18 and PSFHS into data/raw
    python main.py prepare                         images, filled masks, meta table and the 70/10/20 split
    python main.py train --model fetalfusion       train, keep the best checkpoint, score the test split
    python main.py evaluate --run runs/X --tta     score again (four-view flip TTA, or --oracle gates)
    python main.py predict --run runs/X --images a.png    mask, overlay and HC for any image
    python main.py table1 --runs "runs/*_seed0"    Table I with paired tests against FETALFusion
    python main.py ablation --full A B --variants "runs/fetalfusion_no_*"     Table II / III
    python main.py compare A.csv B.csv             paired tests between any two result files
    python main.py hc --run runs/X                 HC agreement (Section III-H)
    python main.py errors --run runs/X             where the errors are (Section III-G)
    python main.py gates --run runs/X              how different the two CDFR gates are
    python main.py figures --runs A B C            Fig. 2a and 2b, Bland-Altman, overlays
    python main.py profile --model fetalfusion     parameters, state-space parameters, latency, memory

`python main.py <command> -h` lists the options of each command.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch

from src import analysis, plots
from src.data import (FetalHeadDataset, counts, download, load_image, make_splits, prepare, read_meta, read_splits,
                      to_input, write_splits)
from src.engine import evaluate, read_rows, train, write_rows
from src.engine import predict as engine_predict
from src.metrics import head_circumference
from src.models import MODELS, PAPER_PARAMS, VARIANTS, build_model, label
from src.models.fetalfusion import FETALFusion
from src.models.mamba import ssm_backend
from src.profiling import count_parameters, latency_ms, peak_training_memory_gb, time_share
from src.utils import (get_device, load_checkpoint, load_json, load_yaml, merge, run_name, save_json, save_yaml,
                       set_seed)

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "train.yaml"


def _cfg(a):
    return merge(load_yaml(a.config), {
        "data.prepared": getattr(a, "prepared", None), "data.splits": getattr(a, "splits", None),
        "train.epochs": getattr(a, "epochs", None), "train.batch_size": getattr(a, "batch_size", None),
        "train.seed": getattr(a, "seed", None), "train.num_workers": getattr(a, "num_workers", None),
        "train.patience": getattr(a, "patience", None), "data.image_size": getattr(a, "image_size", None)})


def _dataset(cfg, split, augment=False):
    d = cfg["data"]
    return FetalHeadDataset(d["prepared"], d["splits"], split, size=int(d["image_size"]), augment=augment)


def _print_summary(rows, title):
    print(f"\n{title}")
    print(f"  {'':8s} {'n':>4s} {'DSC':>7s} {'IoU':>7s} {'HD95':>6s} {'med.':>6s} {'ASD':>6s} {'NSD':>7s} {'>10mm':>6s}")
    for ds in (None, "hc18", "psfhs"):
        if ds and not any(r["dataset"] == ds for r in rows):
            continue
        s = analysis.summarize(rows, ds)
        print(f"  {ds or 'all':8s} {s['n']:4d} {s['dsc']:7.4f} {s['iou']:7.4f} {s['hd95']:6.2f} {s['hd95_median']:6.2f} "
              f"{s['asd']:6.2f} {s['nsd']:7.4f} {s['over_10mm']:6d}" + (f"   ({s['n_missing']} without HD95)" if s["n_missing"] else ""))


# ----------------------------------------------------------------------------------------------- data

def cmd_download(a):
    download(a.raw)


def cmd_prepare(a):
    cfg = _cfg(a)
    rows = prepare(a.raw, cfg["data"]["prepared"], hc18=a.hc18, psfhs=a.psfhs)
    path = Path(cfg["data"]["splits"])
    if path.exists() and not a.resplit:
        print(f"using the existing split in {path}")
    else:
        write_splits(make_splits(rows, seed=int(cfg["data"]["split_seed"])), path)
        print(f"wrote {path}")
    _print_counts(read_splits(path))
    _mask_check(cfg)


def _print_counts(splits):
    c = counts(splits)
    for split in ("train", "val", "test"):
        parts = {ds: c.get((ds, split), 0) for ds in ("hc18", "psfhs")}
        print(f"  {split:5s} {sum(parts.values()):5d}  (HC-18 {parts['hc18']}, PSFHS {parts['psfhs']})")


def _mask_check(cfg):
    """Two checks against Section III-A of the paper: every filled HC-18 test mask gives the
    reference HC within 2.5 mm, and the HC-18 test spacing runs from 0.055 to 0.308 mm/px
    (mean 0.143). The second one is a quick sign of whether a split has the paper's membership."""
    import cv2
    root = Path(cfg["data"]["prepared"])
    splits = read_splits(cfg["data"]["splits"])
    errs, spacing = {}, {}
    for r in read_meta(root / "meta.csv"):
        if r["dataset"] != "hc18":
            continue
        split = splits.get(("hc18", r["name"]), "none")
        mask = cv2.imread(str(root / r["mask"]), cv2.IMREAD_GRAYSCALE) > 127
        errs.setdefault(split, []).append(abs(head_circumference(mask, r["spacing_mm"]) - r["hc_ref_mm"]))
        spacing.setdefault(split, []).append(r["spacing_mm"])
    for split, e in sorted(errs.items()):
        e = np.array(e)
        print(f"  filled HC-18 masks, {split}: HC error mean {e.mean():.2f} mm, max {e.max():.2f} mm, "
              f"{(e <= 2.5).mean() * 100:.1f}% within 2.5 mm")
    if "test" in spacing:
        s = np.array(spacing["test"])
        print(f"  HC-18 test spacing {s.min():.3f} to {s.max():.3f} mm/px, mean {s.mean():.3f} "
              "(paper's split: 0.055 to 0.308, mean 0.143)")


# ----------------------------------------------------------------------------------------------- training

def cmd_train(a):
    cfg = _cfg(a)
    seed = int(cfg["train"]["seed"])
    set_seed(seed)
    device = get_device(a.device)
    model = build_model(a.model, a.variant, a.schedule).to(device)
    name = a.name or run_name(a.model, a.variant, a.schedule, seed)
    out = Path(a.out) / name
    cfg["model"] = {"name": a.model, "variant": a.variant, "schedule": a.schedule, "ssm_backend": ssm_backend()}
    save_yaml(cfg, out / "config.yaml")
    train_set, val_set = _dataset(cfg, "train", augment=True), _dataset(cfg, "val")
    params = count_parameters(model)
    print(f"{label(a.model)} ({a.variant}, schedule {a.schedule}) | {params / 1e6:.2f} M parameters | "
          f"{len(train_set)} train, {len(val_set)} val | {device} | SSM backend {ssm_backend()} | {out}")
    summary = train(model, train_set, val_set, cfg, device, out)
    summary["params_m"] = params / 1e6
    if isinstance(model, FETALFusion):
        summary["ssm_params_m"] = model.ssm_parameters() / 1e6
    save_json(summary, out / "summary.json")
    if not a.no_eval:
        load_checkpoint(model, out / "best.pt", device)
        rows = evaluate(model, _dataset(cfg, "test"), device)
        write_rows(rows, out / "test.csv")
        _print_summary(rows, f"test split, {label(a.model)}")


def _load_run(run, device, checkpoint=None, prepared=None, splits=None, image_size=None):
    cfg = load_yaml(Path(run) / "config.yaml")
    cfg = merge(cfg, {"data.prepared": prepared, "data.splits": splits, "data.image_size": image_size})
    m = cfg["model"]
    model = build_model(m["name"], m.get("variant", "full"), m.get("schedule", "4-4-1-1")).to(device)
    load_checkpoint(model, checkpoint or Path(run) / "best.pt", device)
    return cfg, model


def cmd_evaluate(a):
    device = get_device(a.device)
    if a.run:
        cfg, model = _load_run(a.run, device, a.checkpoint, a.prepared, a.splits, a.image_size)
        out = Path(a.run)
    else:
        if not (a.model and a.checkpoint):
            sys.exit("give --run, or --model and --checkpoint")
        cfg = _cfg(a)
        model = build_model(a.model, a.variant, a.schedule).to(device)
        load_checkpoint(model, a.checkpoint, device)
        out = Path(a.out) / f"eval_{a.model}"
        cfg["model"] = {"name": a.model, "variant": a.variant, "schedule": a.schedule}
        save_yaml(cfg, out / "config.yaml")
    if a.oracle and not isinstance(model, FETALFusion):
        sys.exit("--oracle applies to FETALFusion only")
    rows = evaluate(model, _dataset(cfg, a.split), device, tta=a.tta, oracle=a.oracle)
    path = out / f"{a.split}{'_tta' if a.tta else ''}{'_oracle' if a.oracle else ''}.csv"
    write_rows(rows, path)
    _print_summary(rows, f"{a.split} split{' with TTA' if a.tta else ''}{' with true domain labels' if a.oracle else ''}")
    print(f"\nper-image results: {path}")


# ----------------------------------------------------------------------------------------------- analysis

def _expand(patterns):
    out = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        out.extend(hits if hits else [p])
    return [Path(p) for p in dict.fromkeys(out)]


def _run_label(run):
    cfg_path = Path(run) / "config.yaml"
    if cfg_path.exists():
        m = load_yaml(cfg_path).get("model", {})
        lab = label(m.get("name", Path(run).name))
        if m.get("variant", "full") != "full":
            lab += f" ({m['variant']})"
        if m.get("schedule", "4-4-1-1") != "4-4-1-1":
            lab += f" ({m['schedule']})"
        return lab
    return Path(run).name


def _labels(runs):
    """Display label per run; runs that share a label get their folder name added."""
    labs = [_run_label(r) for r in runs]
    return [f"{l} [{r.name}]" if labs.count(l) > 1 else l for l, r in zip(labs, runs)]


def _is_full_fetalfusion(run):
    m = load_yaml(Path(run) / "config.yaml").get("model", {}) if (Path(run) / "config.yaml").exists() else {}
    return m.get("name") == "fetalfusion" and m.get("variant", "full") == "full" and m.get("schedule", "4-4-1-1") == "4-4-1-1"


def cmd_table1(a):
    runs = _expand(a.runs)
    entries = []
    for run, lab in zip(runs, _labels(runs)):
        rows = read_rows(run / "test.csv")
        tta = run / "test_tta.csv"
        summary = load_json(run / "summary.json") if (run / "summary.json").exists() else {}
        prof = load_json(run / "profile.json") if (run / "profile.json").exists() else {}
        entries.append({"label": lab, "run": run, "rows": rows,
                        "rows_tta": read_rows(tta) if tta.exists() else None,
                        "params_m": summary.get("params_m", prof.get("params_m")), "ms": prof.get("ms_per_image")})
    reference = Path(a.reference) if a.reference else next((e["run"] for e in entries if _is_full_fetalfusion(e["run"])), None)
    table = analysis.table1(entries)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = ["## Table I: held-out test set, mean over images", "", table]
    if reference is not None:
        ref_rows = read_rows(reference / "test.csv")
        others = {e["label"]: e["rows"] for e in entries if e["run"] != reference}
        for ds in (None, "hc18", "psfhs"):
            tests = analysis.compare(ref_rows, others, dataset=ds)
            save_json(tests, out / f"paired_{ds or 'all'}.json")
            text += ["", f"## FETALFusion minus each model, {ds or 'all test images'} "
                     "(bootstrap 95% CI, Wilcoxon p Holm-corrected over all tests in this table)", "",
                     "| Model | Metric | Difference | 95% CI | p (Holm) |", "|---|---|---|---|---|"]
            for t in tests:
                text.append(f"| {t['model']} | {t['metric']} | {t['diff']:+.4f} | [{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] | "
                            f"{t['p_holm']:.2e} |")
    (out / "table1.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    print(f"\nsaved in {out}")


def cmd_ablation(a):
    full = [read_rows(p / "test.csv") for p in _expand(a.full)]
    if len(full) != 2:
        sys.exit("--full needs the two runs of the full model")
    vr = _expand(a.variants)
    variants = {lab: read_rows(p / "test.csv") for p, lab in zip(vr, _labels(vr))}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = []
    for ds in (None, "hc18", "psfhs"):
        f = [[r for r in rows if ds is None or r["dataset"] == ds] for rows in full]
        v = {k: [r for r in rows if ds is None or r["dataset"] == ds] for k, rows in variants.items()}
        res = analysis.ablation(f, v)
        save_json(res, out / f"ablation_{ds or 'all'}.json")
        text += [f"## Ablation, {ds or 'all test images'} (bold: Holm-significant against each run "
                 "and larger than the difference between runs)", "", analysis.ablation_markdown(res), ""]
    by_domain = {lab: analysis.domain_tests(full, rows) for lab, rows in variants.items()}
    save_json(by_domain, out / "ablation_by_domain.json")
    text += ["## Each variant minus each full-model run, by acquisition type "
             "(Holm over the 2 domains x 3 metrics, per run)", "",
             "| Variant | Run | Data | Metric | Difference | 95% CI | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for lab, res in by_domain.items():
        for t in res:
            text.append(f"| {lab} | {t['run'] + 1} | {t['dataset']} | {t['metric']} | {t['diff']:+.4f} | "
                        f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] | {t['p_holm']:.2e} |")
    (out / "ablation.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def cmd_predict(a):
    """Segment any images with a trained run: a mask and an overlay per image, and the head
    circumference when the pixel spacing is known. No acquisition type is needed (averaged gates)."""
    import cv2
    import torch.nn.functional as F

    device = get_device(a.device)
    cfg, model = _load_run(a.run, device, a.checkpoint)
    model.eval()
    size = int(cfg["data"]["image_size"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in _expand(a.images):
        img = load_image(path)
        with torch.no_grad():
            prob = engine_predict(model, to_input(img, size).to(device), tta=a.tta)
            prob = F.interpolate(prob, size=img.shape, mode="bilinear", align_corners=False)[0, 0]
        mask = (prob > 0.5).cpu().numpy().astype(np.uint8)
        cv2.imwrite(str(out / f"{path.stem}_mask.png"), mask * 255)
        overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, contours, -1, (0, 215, 255), max(1, round(max(img.shape) / 300)))
        cv2.imwrite(str(out / f"{path.stem}_overlay.png"), overlay)
        line = f"{path.name}: {int(mask.sum())} head pixels"
        if not mask.any():
            line += " (no head found)"
        elif a.spacing:
            line += f", HC {head_circumference(mask, a.spacing):.1f} mm"
        print(line)
    print(f"masks and overlays in {out}")


def _rows(path):
    p = Path(path)
    return read_rows(p / "test.csv" if p.is_dir() else p)


def cmd_compare(a):
    """Paired tests between two per-image result files: run 1 against run 2, label-free against
    true-label routing, with against without TTA, one domain only, ..."""
    x, y = analysis.match(_rows(a.a), _rows(a.b))
    if a.dataset:
        x = [r for r in x if r["dataset"] == a.dataset]
        y = [r for r in y if r["dataset"] == a.dataset]
    tests = analysis.compare(x, {"b": y})
    print(f"{a.a} minus {a.b}, {len(x)} matched images{f' ({a.dataset})' if a.dataset else ''}; "
          "bootstrap 95% CI, Wilcoxon p Holm-corrected over the five metrics")
    for t in tests:
        print(f"  {t['metric']:5s} {t['mean_a']:9.4f} {t['mean_b']:9.4f}   difference {t['diff']:+.4f} "
              f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}]   p {t['p_holm']:.2e}")


def cmd_hc(a):
    rows = read_rows(Path(a.run) / "test.csv")
    res = analysis.hc_agreement(rows)
    if a.compare:
        from src.stats import paired
        other = read_rows(Path(a.compare) / "test.csv")
        x, y = analysis.match(rows, other)
        x = [r for r in x if r["dataset"] == "hc18"]
        y = [r for r in y if r["dataset"] == "hc18"]
        ex = [abs(r["hc_pred_mm"] - r["hc_ref_mm"]) for r in x]
        ey = [abs(r["hc_pred_mm"] - r["hc_ref_mm"]) for r in y]
        res["compare_absolute_error"] = paired(ex, ey)
    save_json(res, Path(a.run) / "hc_agreement.json")
    print(f"HC-18 test images: {res['n']} ({res['n_missing']} without a predicted HC)")
    print(f"  Pearson r {res['pearson_r']:.4f}   ICC(2,1) {res['icc_2_1']:.4f}")
    print(f"  bias {res['bias']:+.2f} mm   95% limits of agreement [{res['loa_low']:+.2f}, {res['loa_high']:+.2f}] mm")
    print(f"  mean absolute error {res['mae']:.2f} mm   within 5 mm {res['within_5mm'] * 100:.0f}%")
    print(f"  ellipse fitted to the ground-truth mask: mean absolute error {res['gt_ellipse_mae']:.2f} mm "
          f"(max {res['gt_ellipse_max_error']:.2f} mm)")
    if "compare_absolute_error" in res:
        c = res["compare_absolute_error"]
        print(f"  absolute error, this run minus {a.compare}: {c['diff']:+.2f} mm, Wilcoxon p = {c['p']:.2f}")


def cmd_errors(a):
    res = analysis.error_analysis(read_rows(Path(a.run) / "test.csv"))
    save_json(res, Path(a.run) / "errors.json")
    print(f"HC-18 test images below the 5th percentile of HC ({res['hc_cut_mm']:.0f} mm): {res['n_small']}")
    print(f"  mean HD95 {res['hd95_small']:.1f} mm, against {res['hd95_rest']:.1f} mm on the rest")
    for w in res["worst_hc18"]:
        print(f"  {w['name']}: HD95 {w['hd95']:.1f} mm, HC {w['hc_ref_mm']:.0f} mm, predicted area {w['area_ratio']:.2f} x true")
    b = res["bottom_decile_by_dsc"]
    print(f"bottom decile by DSC ({res['bottom_decile_size']} images): {b['psfhs']} PSFHS, {b['hc18']} HC-18")


@torch.no_grad()
def cmd_gates(a):
    device = get_device(a.device)
    cfg, model = _load_run(a.run, device)
    if not isinstance(model, FETALFusion) or model.bottleneck.shared:
        sys.exit("gates: needs a FETALFusion run with two domain gates")
    model.eval()
    ds = _dataset(cfg, "test")
    cos, diff = [], []
    for i in range(len(ds)):
        g = model.bottleneck.gates(model.bottleneck_input(ds[i]["image"][None].to(device)))[:, 0]   # (2, C)
        cos.append(torch.nn.functional.cosine_similarity(g[0], g[1], dim=0).item())
        diff.append((g[0] - g[1]).abs().mean().item())
    res = {"n": len(ds), "cosine_similarity": float(np.mean(cos)), "mean_abs_difference": float(np.mean(diff))}
    save_json(res, Path(a.run) / "gates.json")
    print(f"{len(ds)} test images: cosine similarity of the two gate vectors {res['cosine_similarity']:.2f}, "
          f"mean per-channel difference {res['mean_abs_difference']:.2f}")


def cmd_figures(a):
    runs = _expand(a.runs)
    labels = _labels(runs)
    data = {lab: read_rows(r / "test.csv") for r, lab in zip(runs, labels)}
    out = Path(a.out)
    plots.hd95_cdf(data, out / "fig2a_hd95_cdf.png")
    plots.hd95_vs_hc(dict(list(data.items())[:2]), out / "fig2b_hd95_vs_hc.png")
    first = runs[0]
    plots.bland_altman(data[labels[0]], out / "bland_altman.png")
    if (first / "summary.json").exists():
        plots.training_curves(load_json(first / "summary.json")["history"], out / "training_curves.png")
    if a.overlays and (first / "best.pt").exists():
        _overlays(first, data[labels[0]], out / "overlays.png", get_device(a.device))
    print(f"figures in {out}")


@torch.no_grad()
def _overlays(run, rows, path, device):
    import cv2
    from src.engine import predict
    cfg, model = _load_run(run, device)
    model.eval()
    ds = _dataset(cfg, "test")
    index = {(r["dataset"], r["name"]): i for i, r in enumerate(ds.items)}
    picks = []
    for d in ("hc18", "psfhs"):
        part = sorted((r for r in rows if r["dataset"] == d and not np.isnan(r["hd95"])), key=lambda r: r["hd95"])
        if part:
            picks += [part[len(part) // 2], part[-1]]
    examples = []
    for r in picks:
        i = index[(r["dataset"], r["name"])]
        gt, _, meta = ds.native(i)
        p = predict(model, ds[i]["image"][None].to(device))[0, 0].cpu().numpy()
        p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
        img = cv2.imread(str(Path(cfg["data"]["prepared"]) / meta["image"]), cv2.IMREAD_GRAYSCALE) / 255.0
        examples.append((f"{meta['name']}  HD95 {r['hd95']:.2f} mm", img, gt, p))
    plots.overlays(examples, path)


def cmd_profile(a):
    device = get_device(a.device)
    names = list(MODELS) if a.model == "all" else [a.model]
    print(f"SSM backend: {ssm_backend()}  device: {device}")
    print(f"{'model':28s}{'params (M)':>11s}{'paper':>7s}{'SSM (M)':>9s}{'ms/img':>8s}{'mem (GB)':>9s}")
    for n in names:
        variant, schedule = (a.variant, a.schedule) if n == "fetalfusion" else ("full", "4-4-1-1")
        label = n + ("" if variant == "full" else f" {variant}") + ("" if schedule == "4-4-1-1" else f" {schedule}")
        paper = PAPER_PARAMS.get(n) if label == n else None          # Table I lists the full models only
        try:
            model = build_model(n, variant, schedule).to(device)
        except Exception as e:      # e.g. ImageNet weights without internet
            print(f"{label:28s} skipped: {e}")
            continue
        params = count_parameters(model) / 1e6
        ssm = model.ssm_parameters() / 1e6 if isinstance(model, FETALFusion) else None
        ms = latency_ms(model, device, runs=a.runs) if a.timing else None
        share = None
        if a.timing and isinstance(model, FETALFusion) and model.config["ssm"]:
            share = time_share(model, [model.encoder1.mamba_block, model.decoder1.mamba], device)
        mem = peak_training_memory_gb(model, device) if a.timing else None
        print(f"{label:28s}{params:11.2f}{(f'{paper:7.1f}' if paper else ' ' * 7)}"
              f"{(f'{ssm:9.2f}' if ssm is not None else ' ' * 9)}{(f'{ms:8.1f}' if ms else ' ' * 8)}"
              f"{(f'{mem:9.2f}' if mem else ' ' * 9)}")
        if share is not None:
            print(f"{'':28s}share of the forward time in the two 128^2 state-space blocks: {share * 100:.0f}%")
        if a.run and len(names) == 1:
            save_json({"params_m": params, "ssm_params_m": ssm, "ms_per_image": ms, "peak_memory_gb_batch8": mem,
                       "share_128_ssm_blocks": share, "device": str(device), "ssm_backend": ssm_backend()},
                      Path(a.run) / "profile.json")


# ----------------------------------------------------------------------------------------------- parser

def build_parser():
    p = argparse.ArgumentParser(description="FETALFusion on HC-18 + PSFHS")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, data=True):
        sp.add_argument("--config", default=str(DEFAULT_CONFIG))
        sp.add_argument("--device", help="cuda, mps or cpu (default: cuda if available)")
        if data:
            sp.add_argument("--prepared", help="prepared data folder (default from the config)")
            sp.add_argument("--splits", help="split file (default splits/splits.csv)")

    def model_args(sp, required=True):
        sp.add_argument("--model", required=required, choices=list(MODELS))
        sp.add_argument("--variant", default="full", choices=list(VARIANTS), help="FETALFusion ablation variant")
        sp.add_argument("--schedule", default="4-4-1-1", help="FETALFusion scan directions per stage, e.g. 1-1-1-1")

    sp = sub.add_parser("download", help="download HC-18 and PSFHS")
    sp.add_argument("--raw", default="data/raw")
    sp.set_defaults(func=cmd_download)

    sp = sub.add_parser("prepare", help="filled masks, meta table, split")
    common(sp)
    sp.add_argument("--raw", default="data/raw", help="folder written by download")
    sp.add_argument("--hc18", help="HC-18 folder anywhere else (e.g. a Kaggle input); searched recursively")
    sp.add_argument("--psfhs", help="PSFHS folder anywhere else; searched recursively")
    sp.add_argument("--resplit", action="store_true", help="make a new split even if the split file exists")
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("train", help="train one model and score the test split")
    common(sp)
    model_args(sp)
    for opt, typ in (("--epochs", int), ("--batch_size", int), ("--seed", int), ("--num_workers", int),
                     ("--patience", int), ("--image_size", int)):
        sp.add_argument(opt, type=typ)
    sp.add_argument("--name", help="run folder name (default: model, variant, schedule and seed)")
    sp.add_argument("--out", default="runs")
    sp.add_argument("--no_eval", action="store_true")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("evaluate", help="per-image metrics at native resolution")
    common(sp)
    sp.add_argument("--run", help="a run folder made by train")
    model_args(sp, required=False)
    sp.add_argument("--checkpoint", help="weights file (default: best.pt of the run)")
    sp.add_argument("--split", default="test", choices=["train", "val", "test"])
    sp.add_argument("--tta", action="store_true", help="four-view flip test-time augmentation")
    sp.add_argument("--oracle", action="store_true", help="FETALFusion: route the gates with the true domain label")
    sp.add_argument("--image_size", type=int)
    sp.add_argument("--out", default="runs")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("predict", help="segment any images with a trained run")
    common(sp, data=False)
    sp.add_argument("--run", required=True, help="a run folder made by train")
    sp.add_argument("--checkpoint", help="weights file (default: best.pt of the run)")
    sp.add_argument("--images", nargs="+", required=True, help="image files or patterns (PNG, JPEG, MHA)")
    sp.add_argument("--spacing", type=float, help="pixel spacing in mm, to report the head circumference")
    sp.add_argument("--tta", action="store_true", help="four-view flip test-time augmentation")
    sp.add_argument("--out", default="predictions")
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("table1", help="Table I and paired tests against FETALFusion")
    sp.add_argument("--runs", nargs="+", required=True)
    sp.add_argument("--reference", help="FETALFusion run to compare against (default: the first FETALFusion run)")
    sp.add_argument("--out", default="results")
    sp.set_defaults(func=cmd_table1)

    sp = sub.add_parser("ablation", help="Tables II and III against two runs of the full model")
    sp.add_argument("--full", nargs="+", required=True)
    sp.add_argument("--variants", nargs="+", required=True)
    sp.add_argument("--out", default="results")
    sp.set_defaults(func=cmd_ablation)

    sp = sub.add_parser("compare", help="paired tests between two per-image result files")
    sp.add_argument("a", help="result csv, or a run folder (its test.csv)")
    sp.add_argument("b", help="result csv, or a run folder (its test.csv)")
    sp.add_argument("--dataset", choices=["hc18", "psfhs"], help="one acquisition type only")
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("hc", help="HC agreement on the HC-18 test images")
    sp.add_argument("--run", required=True)
    sp.add_argument("--compare", help="another run: paired test of the absolute HC errors")
    sp.set_defaults(func=cmd_hc)

    sp = sub.add_parser("errors", help="largest errors by head size and acquisition type")
    sp.add_argument("--run", required=True)
    sp.set_defaults(func=cmd_errors)

    sp = sub.add_parser("gates", help="similarity of the two CDFR gates on the test images")
    common(sp, data=False)
    sp.add_argument("--run", required=True)
    sp.set_defaults(func=cmd_gates)

    sp = sub.add_parser("figures", help="Fig. 2a/2b, Bland-Altman, training curves, overlays")
    sp.add_argument("--runs", nargs="+", required=True,
                    help="all go into Fig. 2a; the first two into Fig. 2b (first filled, second hollow)")
    sp.add_argument("--out", default="results/figures")
    sp.add_argument("--overlays", action="store_true", help="also draw predicted outlines (needs best.pt)")
    sp.add_argument("--device")
    sp.set_defaults(func=cmd_figures)

    sp = sub.add_parser("profile", help="parameters, state-space parameters, latency, peak memory")
    sp.add_argument("--model", default="all", choices=["all"] + list(MODELS))
    sp.add_argument("--variant", default="full", choices=list(VARIANTS))
    sp.add_argument("--schedule", default="4-4-1-1")
    sp.add_argument("--timing", action="store_true", help="also measure latency and peak training memory")
    sp.add_argument("--runs", type=int, default=50, help="forward passes for the latency mean")
    sp.add_argument("--run", help="save the numbers as profile.json in this run folder")
    sp.add_argument("--device")
    sp.set_defaults(func=cmd_profile)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
