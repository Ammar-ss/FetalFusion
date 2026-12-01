"""The whole command line on the fake data, CPU, 64 x 64 images, two epochs."""
import json

import numpy as np
import pytest

import main as cli
from src.engine import read_rows
from src.utils import load_yaml, save_yaml


@pytest.fixture(scope="module")
def setup(raw, tmp_path_factory):
    base = tmp_path_factory.mktemp("work")
    prepared, splits, runs = base / "prepared", base / "splits.csv", base / "runs"
    cfg = load_yaml(cli.DEFAULT_CONFIG)
    cfg["train"].update(lr=3e-3, warmup_epochs=0)          # learn something in two epochs
    save_yaml(cfg, base / "fast.yaml")
    cli.main(["prepare", "--raw", str(raw), "--prepared", str(prepared), "--splits", str(splits)])
    common = ["--config", str(base / "fast.yaml"), "--prepared", str(prepared), "--splits", str(splits),
              "--image_size", "64", "--epochs", "2", "--batch_size", "4", "--num_workers", "0", "--device", "cpu",
              "--out", str(runs)]
    for args in (["--model", "fetalfusion"], ["--model", "fetalfusion", "--seed", "1"],
                 ["--model", "fetalfusion", "--variant", "no_landmarks"],
                 ["--model", "fetalfusion", "--variant", "shared_gate"],
                 ["--model", "fetalfusion", "--schedule", "1-1-1-1"],
                 ["--model", "umamba"], ["--model", "unet"]):
        cli.main(["train"] + args + common)
    return prepared, splits, runs


def test_train_outputs(setup):
    _, _, runs = setup
    run = runs / "fetalfusion_seed0"
    for f in ("config.yaml", "train_log.csv", "best.pt", "summary.json", "test.csv"):
        assert (run / f).exists(), f
    s = json.loads((run / "summary.json").read_text())
    assert round(s["params_m"], 1) == 16.8 and round(s["ssm_params_m"], 2) == 3.20
    rows = read_rows(run / "test.csv")
    assert any(np.isfinite(r["hd95"]) for r in rows)          # some heads found, so surface metrics ran
    assert (runs / "fetalfusion_sched1-1-1-1_seed0" / "test.csv").exists()


def test_evaluate_tta_and_oracle(setup):
    prepared, splits, runs = setup
    run = runs / "fetalfusion_seed0"
    for extra in ([], ["--tta"], ["--oracle"]):
        cli.main(["evaluate", "--run", str(run), "--image_size", "64", "--device", "cpu"] + extra)
    for f in ("test.csv", "test_tta.csv", "test_oracle.csv"):
        lines = (run / f).read_text().strip().splitlines()
        assert len(lines) == 1 + 8      # header + 4 HC-18 + 4 PSFHS test images


def test_analysis_commands(setup, tmp_path):
    _, _, runs = setup
    ff, ff1 = runs / "fetalfusion_seed0", runs / "fetalfusion_seed1"
    if not (ff / "test_oracle.csv").exists():
        cli.main(["evaluate", "--run", str(ff), "--device", "cpu", "--oracle"])
    cli.main(["evaluate", "--run", str(runs / "umamba_seed0"), "--image_size", "64", "--device", "cpu", "--tta"])
    cli.main(["table1", "--runs", str(runs / "unet_seed0"), str(runs / "umamba_seed0"), str(ff), "--out", str(tmp_path)])
    text = (tmp_path / "table1.md").read_text()
    assert "U-Mamba" in text and "**FETALFusion**" in text and "p (Holm)" in text
    cli.main(["ablation", "--full", str(ff), str(ff1), "--variants", str(runs / "fetalfusion_no_landmarks_seed0"),
              str(runs / "fetalfusion_shared_gate_seed0"), str(runs / "fetalfusion_sched1-1-1-1_seed0"),
              "--out", str(tmp_path)])
    assert "Full model (2 runs)" in (tmp_path / "ablation.md").read_text()
    assert "Each variant minus each full-model run" in (tmp_path / "ablation.md").read_text()
    cli.main(["compare", str(ff / "test.csv"), str(ff / "test_oracle.csv")])
    cli.main(["compare", str(ff), str(runs / "umamba_seed0"), "--dataset", "psfhs"])
    cli.main(["hc", "--run", str(ff), "--compare", str(runs / "umamba_seed0")])
    cli.main(["errors", "--run", str(ff)])
    cli.main(["gates", "--run", str(ff), "--device", "cpu"])
    assert 0 <= json.loads((ff / "gates.json").read_text())["mean_abs_difference"] <= 1
    cli.main(["figures", "--runs", str(ff), str(runs / "umamba_seed0"), "--out", str(tmp_path / "fig"),
              "--overlays", "--device", "cpu"])
    for f in ("fig2a_hd95_cdf.png", "fig2b_hd95_vs_hc.png", "bland_altman.png", "training_curves.png", "overlays.png"):
        assert (tmp_path / "fig" / f).exists(), f


def test_predict(setup, raw, tmp_path, capsys):
    _, _, runs = setup
    hc_image = raw / "hc18" / "training_set" / "001_HC.png"
    ps_image = next((raw / "psfhs").rglob("image_mha/*.mha"))
    cli.main(["predict", "--run", str(runs / "fetalfusion_seed0"), "--device", "cpu", "--images", str(hc_image),
              str(ps_image), "--spacing", "0.15", "--tta", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "001_HC.png" in out and ps_image.name in out
    import cv2
    for p in (hc_image, ps_image):
        mask = cv2.imread(str(tmp_path / f"{p.stem}_mask.png"), cv2.IMREAD_GRAYSCALE)
        overlay = cv2.imread(str(tmp_path / f"{p.stem}_overlay.png"))
        native = (136, 200) if p == hc_image else (64, 64)
        assert mask.shape == native and overlay.shape == native + (3,) and set(np.unique(mask)) <= {0, 255}


def test_profile(capsys):
    cli.main(["profile", "--model", "fetalfusion", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "16.84" in out and "3.20" in out
