"""The table and section logic on per-image rows with known answers (no training needed)."""
import numpy as np
import pytest

from src import analysis


def rows(n_hc=200, n_ps=271, hd_hc=2.0, hd_ps=1.5, dsc=0.96, nsd=0.88, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    out = []
    hc_ref = np.linspace(60, 340, n_hc)
    for i in range(n_hc):
        small = i < 10                                   # the ten smallest heads
        out.append({"dataset": "hc18", "name": f"{i:03d}_HC", "dsc": dsc - (0.05 if small else 0) + shift,
                    "iou": 0.92, "hd95": (8.0 if small else hd_hc) + rng.normal(0, 0.05) - shift * 10,
                    "asd": 0.7, "nsd": nsd + shift, "pred_area": 1.5 if small else 1.0, "gt_area": 1.0,
                    "hc_pred_mm": hc_ref[i] + 0.5, "hc_gt_mm": hc_ref[i] + 1.0, "hc_ref_mm": hc_ref[i]})
    for i in range(n_ps):
        out.append({"dataset": "psfhs", "name": f"{i:05d}", "dsc": dsc - 0.01 + shift, "iou": 0.92,
                    "hd95": hd_ps + rng.normal(0, 0.05) - shift * 10, "asd": 0.7, "nsd": nsd + shift,
                    "pred_area": 1.0, "gt_area": 1.0, "hc_pred_mm": np.nan, "hc_gt_mm": np.nan, "hc_ref_mm": np.nan})
    return out


def test_summarize_counts_and_medians():
    r = rows()
    s = analysis.summarize(r)
    assert s["n"] == 471 and s["over_10mm"] == 0 and s["n_missing"] == 0
    assert analysis.summarize(r, "hc18")["n"] == 200
    r[0]["hd95"] = 12.0
    r[1]["hd95"] = float("nan")
    s = analysis.summarize(r)
    assert s["over_10mm"] == 1 and s["n_missing"] == 1


def test_error_analysis_small_heads_and_bottom_decile():
    res = analysis.error_analysis(rows())
    assert res["n_small"] == 10
    assert res["hd95_small"] == pytest.approx(8.0, abs=0.1) and res["hd95_rest"] == pytest.approx(2.0, abs=0.05)
    assert all(w["area_ratio"] == 1.5 for w in res["worst_hc18"])
    assert res["bottom_decile_size"] == 47                       # 10% of 471
    assert res["bottom_decile_by_dsc"] == {"hc18": 10, "psfhs": 37}


def test_hc_agreement():
    res = analysis.hc_agreement(rows())
    assert res["n"] == 200 and res["bias"] == pytest.approx(0.5) and res["mae"] == pytest.approx(0.5)
    assert res["gt_ellipse_mae"] == pytest.approx(1.0) and res["within_5mm"] == 1.0


def test_ablation_counts_only_clear_effects():
    full = [rows(seed=1), rows(seed=2)]
    variants = {"same": rows(seed=3), "worse": rows(seed=4, shift=-0.01)}
    res = analysis.ablation(full, variants)
    assert not res["variants"]["same"]["dsc"]["counts"]
    worse = res["variants"]["worse"]
    assert worse["dsc"]["counts"] and worse["dsc"]["delta"] == pytest.approx(-0.01)
    assert worse["hd95"]["counts"] and worse["hd95"]["delta"] == pytest.approx(0.1, abs=0.02)
    assert all(p < 0.05 for p in worse["nsd"]["p_holm"])
    md = analysis.ablation_markdown(res)
    assert "**-0.0100**" in md and "Full model (2 runs)" in md


def test_domain_tests_are_holm_corrected_over_six():
    full = [rows(seed=1), rows(seed=2)]
    res = analysis.domain_tests(full, rows(seed=4, shift=-0.01))
    assert len(res) == 2 * 2 * 3                                 # runs x domains x metrics
    for k in (0, 1):
        part = [t for t in res if t["run"] == k]
        assert all(t["p_holm"] >= t["p"] for t in part)


def test_table1_marks_the_reference():
    entries = [{"label": "U-Mamba", "rows": rows(seed=1), "params_m": 7.28, "ms": 11.8},
               {"label": "FETALFusion", "rows": rows(seed=2), "rows_tta": rows(seed=3), "params_m": 16.84}]
    md = analysis.table1(entries)
    assert "| U-Mamba | 7.3 | 11.8 |" in md and "| **FETALFusion** | 16.8 |  |" in md
