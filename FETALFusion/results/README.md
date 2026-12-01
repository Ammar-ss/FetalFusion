# Results

Tables and test outputs written by `main.py table1` and `main.py ablation` (default output folder).

Every analysis command reads per-image result files, one row per test image, written by
`main.py evaluate` into each run folder:

| File | Inference |
|---|---|
| `test.csv` | label-free (averaged CDFR gates), no TTA: Table I, II, III |
| `test_tta.csv` | four-view flip TTA: the TTA columns of Table I |
| `test_oracle.csv`, `test_tta_oracle.csv` | gates routed with the true acquisition type (Section III-C) |

Columns: `dataset, name, dsc, iou, hd95, asd, nsd, pred_area, gt_area, hc_pred_mm, hc_gt_mm, hc_ref_mm`
(distances in mm at native resolution; HC columns for HC-18 only).

A folder holding only these csv files (and optionally `summary.json` and `profile.json`) works
as a run for `table1`, `ablation`, `compare`, `hc`, `errors` and `figures`, so per-image results
of finished runs can be analysed without the checkpoints.
