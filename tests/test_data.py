import hashlib

import cv2
import numpy as np
import pytest

from src.data import FetalHeadDataset, fill_outline, make_splits, prepare, read_meta, write_splits


def test_split_sizes_match_the_paper():
    meta = [{"dataset": "hc18", "name": f"h{i:04d}"} for i in range(999)] + \
           [{"dataset": "psfhs", "name": f"p{i:05d}"} for i in range(1358)]
    rows = make_splits(meta, seed=42)
    c = {}
    for r in rows:
        c[(r["dataset"], r["split"])] = c.get((r["dataset"], r["split"]), 0) + 1
    assert (c[("hc18", "train")], c[("hc18", "val")], c[("hc18", "test")]) == (699, 100, 200)
    assert (c[("psfhs", "train")], c[("psfhs", "val")], c[("psfhs", "test")]) == (951, 136, 271)
    assert sum(v for (d, s), v in c.items() if s == "train") == 1650
    assert sum(v for (d, s), v in c.items() if s == "val") == 236
    assert sum(v for (d, s), v in c.items() if s == "test") == 471
    assert make_splits(meta, seed=42) == rows


def test_fill_closed_open_and_cut_outlines():
    ann = np.zeros((136, 200), np.uint8)
    cv2.ellipse(ann, ((100, 68), (90, 60), 0), 255, 1)
    truth = np.zeros_like(ann)
    cv2.ellipse(truth, ((100, 68), (90, 60), 0), 1, -1)
    mask, steps = fill_outline(ann)
    assert steps == 0 and abs(int(mask.sum()) - int(truth.sum())) / truth.sum() < 0.05
    gap = ann.copy()
    ys, xs = np.nonzero(gap)
    gap[ys[0], xs[0]] = 0
    mask, steps = fill_outline(gap)
    assert steps >= 1 and mask[68, 100] == 1
    cut = np.zeros((136, 200), np.uint8)
    cv2.ellipse(cut, ((190, 68), (90, 60), 0), 255, 1)
    mask, steps = fill_outline(cut)
    assert steps == -1 and mask[68, 190] == 1


def test_download_unpacks_and_keeps_what_is_there(raw, tmp_path, monkeypatch):
    """`download` against a fake Zenodo serving zips of the fake data, then `prepare` on the result."""
    import importlib
    import io
    import zipfile

    P = importlib.import_module("src.data.prepare")      # the module, not the function of the same name

    def zipped(folder, prefix=""):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    z.write(p, prefix + p.relative_to(folder).as_posix())
        return buf.getvalue()

    served = {P.HC18_URLS["training_set.zip"]: zipped(raw / "hc18" / "training_set", "training_set/"),
              P.HC18_URLS["training_set_pixel_size_and_HC.csv"]:
                  (raw / "hc18" / "training_set_pixel_size_and_HC.csv").read_bytes(),
              P.PSFHS_URL: zipped(raw / "psfhs")}
    fetched = []

    class Response:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield self.data

    def fake_get(url, **kwargs):
        fetched.append(url)
        return Response(served[url])

    monkeypatch.setattr(P.requests, "get", fake_get)
    monkeypatch.setattr(P, "PSFHS_MD5", "0" * 32)                 # a corrupted download is refused ...
    with pytest.raises(SystemExit):
        P.download(tmp_path / "raw")
    assert not any((tmp_path / "raw" / "psfhs").glob("PSFHS.zip*"))
    monkeypatch.setattr(P, "PSFHS_MD5", hashlib.md5(served[P.PSFHS_URL]).hexdigest())   # ... a good one kept
    fetched.clear()
    P.download(tmp_path / "raw")
    assert fetched == [P.PSFHS_URL]              # HC-18 was already unpacked by the first call
    rows = P.prepare(tmp_path / "raw", tmp_path / "prepared")
    assert len(rows) == 40
    P.download(tmp_path / "raw")                 # everything in place: nothing is fetched again
    assert fetched == [P.PSFHS_URL]


def test_prepare_from_any_folders(raw, tmp_path):
    """Datasets in arbitrary places (a Kaggle input, a manual download) via --hc18 / --psfhs."""
    import shutil

    shutil.copytree(raw / "hc18", tmp_path / "somewhere" / "hc-18-dataset" / "v2")
    shutil.copytree(raw / "psfhs", tmp_path / "elsewhere" / "psfhs-zenodo")
    rows = prepare(tmp_path / "unused", tmp_path / "prepared",
                   hc18=tmp_path / "somewhere", psfhs=tmp_path / "elsewhere")
    assert sum(r["dataset"] == "hc18" for r in rows) == 20 and sum(r["dataset"] == "psfhs" for r in rows) == 20


@pytest.fixture(scope="module")
def prepared(raw, tmp_path_factory):
    out = tmp_path_factory.mktemp("prepared")
    rows = prepare(raw, out)
    write_splits(make_splits(rows, seed=42), out / "splits.csv")
    return out


def test_prepare_writes_images_masks_and_meta(prepared):
    meta = read_meta(prepared / "meta.csv")
    hc = [r for r in meta if r["dataset"] == "hc18"]
    ps = [r for r in meta if r["dataset"] == "psfhs"]
    assert len(hc) == 20 and len(ps) == 20
    assert hc[0]["dilations"] >= 1 and all(r["dilations"] == 0 for r in hc[1:])
    assert all(r["spacing_mm"] == 0.28 for r in ps) and all(np.isnan(r["hc_ref_mm"]) for r in ps)
    m = cv2.imread(str(prepared / ps[0]["mask"]), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(m)) == {0, 255} and m[56, 6] == 0       # pubic symphysis (label 1) is not head


@pytest.mark.parametrize("augment", [False, True])
def test_dataset_items(prepared, augment):
    ds = FetalHeadDataset(prepared, prepared / "splits.csv", "train", size=64, augment=augment)
    item = ds[0]
    assert item["image"].shape == (1, 64, 64) and item["mask"].shape == (1, 64, 64)
    assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}
    gt, spacing, meta = ds.native(0)
    assert gt.shape == (meta["height"], meta["width"])
    assert {d for d in ds.domains()} == {"hc18", "psfhs"}
