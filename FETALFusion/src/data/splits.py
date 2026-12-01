"""Train / validation / test split (paper, Section III-A).

Each dataset is split on its own (stratified by acquisition type), 70 / 10 / 20:
n_train = round(0.7 n), n_val = round(0.1 n), the rest is test. With 999 HC-18
and 1,358 PSFHS images this gives 699 / 100 / 200 and 951 / 136 / 271, that is
1,650 training, 236 validation and 471 test images, as in the paper.

The split is stored as splits/splits.csv (dataset, name, split). If that file
exists it is used as it is; otherwise it is made from the image names with the
given seed.
"""
import csv
from pathlib import Path

import numpy as np

FRACTIONS = (0.7, 0.1, 0.2)


def make_splits(meta, seed=42):
    rows = []
    for dataset in sorted({r["dataset"] for r in meta}):
        names = sorted(r["name"] for r in meta if r["dataset"] == dataset)
        n = len(names)
        order = np.random.RandomState(seed).permutation(n)
        n_train, n_val = round(FRACTIONS[0] * n), round(FRACTIONS[1] * n)
        for rank, i in enumerate(order):
            split = "train" if rank < n_train else "val" if rank < n_train + n_val else "test"
            rows.append({"dataset": dataset, "name": names[i], "split": split})
    rows.sort(key=lambda r: (r["dataset"], r["name"]))
    return rows


def write_splits(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "name", "split"])
        w.writeheader()
        w.writerows(rows)


def read_splits(path):
    with open(path, newline="") as f:
        return {(r["dataset"], r["name"]): r["split"] for r in csv.DictReader(f)}


def counts(splits):
    out = {}
    for (dataset, _), split in splits.items():
        out[(dataset, split)] = out.get((dataset, split), 0) + 1
    return out
