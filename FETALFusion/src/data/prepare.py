"""Download HC-18 and PSFHS and turn them into one folder of images, masks and a meta table.

    data/raw/hc18/       training_set/ and training_set_pixel_size_and_HC.csv (Zenodo record 1327317,
                         version 2 of doi:10.5281/zenodo.1322001)
    data/raw/psfhs/      PSFHS.zip unpacked, with image_mha/ and label_mha/ (Zenodo record 10969427)
    data/prepared/
        hc18/images/*.png   hc18/masks/*.png     native resolution, mostly 800 x 540
        psfhs/images/*.png  psfhs/masks/*.png    256 x 256
        meta.csv            dataset, name, image, mask, height, width, spacing_mm, hc_ref_mm, dilations

HC-18 (paper, Section III-A): annotations are ellipse outlines. Each outline is
filled; when it does not close, it is dilated one step at a time until it does
(the number of steps is kept in meta.csv; an outline cut by the image edge is
filled by fitting an ellipse, stored as -1). The HC-18 test set has no masks and
is not used. PSFHS: label 2 (fetal head) of the three-class label map. PSFHS
has no pixel spacing, so a nominal 0.28 mm/px is used for every image.
"""
import csv
import hashlib
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import requests
from scipy import ndimage

HC18_RECORD = "https://zenodo.org/records/1327317"
PSFHS_RECORD = "https://zenodo.org/records/10969427"
HC18_URLS = {
    "training_set.zip": f"{HC18_RECORD}/files/training_set.zip",
    "training_set_pixel_size_and_HC.csv": f"{HC18_RECORD}/files/training_set_pixel_size_and_HC.csv",
}
PSFHS_URL = f"{PSFHS_RECORD}/files/PSFHS.zip"
PSFHS_MD5 = "86fe4e0556179c7b7d23e78ff0126e0e"       # as listed on the Zenodo record
PSFHS_SPACING_MM = 0.28
PSFHS_HEAD_LABEL = 2
META_FIELDS = ["dataset", "name", "image", "mask", "height", "width", "spacing_mm", "hc_ref_mm", "dilations"]


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url, path, md5=None):
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        print(f"have {path.name}")
        return
    print(f"downloading {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    except requests.RequestException as e:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"could not download {url} ({e}).\nDownload it from the record page in a browser "
                         f"and save it as {path}, then run the command again.")
    if md5 and _md5(tmp) != md5:
        tmp.unlink()
        raise SystemExit(f"{path.name} from {url} is incomplete or changed (md5 differs from {md5}); "
                         "run the command again")
    tmp.rename(path)


def download(raw_root):
    """Fetch and unpack both datasets; whatever is already in place (downloaded by hand) is kept."""
    hc, ps = Path(raw_root) / "hc18", Path(raw_root) / "psfhs"
    if not any(hc.rglob("*_Annotation.png")):
        _download(HC18_URLS["training_set.zip"], hc / "training_set.zip")
        with zipfile.ZipFile(hc / "training_set.zip") as z:
            z.extractall(hc)
    if not any(hc.rglob("training_set_pixel_size_and_HC.csv")):
        _download(HC18_URLS["training_set_pixel_size_and_HC.csv"], hc / "training_set_pixel_size_and_HC.csv")
    if not any(ps.rglob("*.mha")):
        _download(PSFHS_URL, ps / "PSFHS.zip", md5=PSFHS_MD5)
        with zipfile.ZipFile(ps / "PSFHS.zip") as z:
            z.extractall(ps)
    print(f"data in {Path(raw_root)}")


def fill_outline(annotation, max_dilations=5):
    """Filled head mask from an HC-18 outline image.

    Returns (mask uint8 {0,1}, dilation steps used). If the outline still does not
    close after `max_dilations` steps (for example an ellipse cut by the image edge),
    an ellipse is fitted to the outline pixels and filled, and the steps are -1.
    """
    outline = annotation > 20
    for steps in range(max_dilations + 1):
        ring = ndimage.binary_dilation(outline, iterations=steps) if steps else outline
        filled = ndimage.binary_fill_holes(ring)
        if filled.sum() > 2 * ring.sum():      # the inside got filled: the outline is closed
            return filled.astype(np.uint8), steps
    ys, xs = np.nonzero(outline)
    mask = np.zeros(annotation.shape, np.uint8)
    cv2.ellipse(mask, cv2.fitEllipse(np.stack([xs, ys], 1).astype(np.float32)), 1, thickness=-1)
    mask[outline] = 1
    return mask, -1


def _read_hc18_csv(path):
    out = {}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row:
                out[row[0].strip()] = (float(row[1]), float(row[2]))
    return out


def _find(root, pattern, what):
    hits = sorted(Path(root).rglob(pattern))
    if not hits:
        raise SystemExit(f"no {what} under {root}; run `python main.py download` or see the README")
    return hits[0]


def prepare_hc18(root, out):
    """root: any folder holding the unpacked HC-18 training set and its csv, at any depth."""
    root = Path(root)
    src = _find(root, "*_Annotation.png", "HC-18 training images").parent
    sizes = _read_hc18_csv(_find(root, "training_set_pixel_size_and_HC.csv", "HC-18 pixel size csv"))
    (out / "hc18" / "images").mkdir(parents=True, exist_ok=True)
    (out / "hc18" / "masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for img_path in sorted(p for p in src.glob("*.png") if "Annotation" not in p.name):
        ann = cv2.imread(str(src / img_path.name.replace(".png", "_Annotation.png")), cv2.IMREAD_GRAYSCALE)
        mask, steps = fill_outline(ann)
        img_rel, mask_rel = f"hc18/images/{img_path.name}", f"hc18/masks/{img_path.name}"
        shutil.copyfile(img_path, out / img_rel)
        cv2.imwrite(str(out / mask_rel), mask * 255)
        spacing, hc = sizes[img_path.name]
        rows.append(dict(dataset="hc18", name=img_path.stem, image=img_rel, mask=mask_rel, height=ann.shape[0],
                         width=ann.shape[1], spacing_mm=spacing, hc_ref_mm=hc, dilations=steps))
    n_dil = sum(r["dilations"] > 0 for r in rows)
    n_fit = sum(r["dilations"] < 0 for r in rows)
    print(f"HC-18: {len(rows)} images, {n_dil} outlines needed dilation to close"
          + (f", {n_fit} filled by ellipse fitting" if n_fit else ""))
    return rows


def _mha_to_2d(arr):
    """SimpleITK array -> 2D. A 3-slice (or 3-channel) array gives its middle slice, as in the
    training notebook; the channels of a grey image stored as colour are identical anyway."""
    arr = np.squeeze(arr)
    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2] if arr.shape[0] <= 4 else arr[..., arr.shape[-1] // 2]
    return arr


def read_mha_uint8(path):
    """A MetaImage file as a 2D uint8 image, min-max scaled to 0-255 (how PSFHS images are prepared)."""
    import SimpleITK as sitk

    img = _mha_to_2d(sitk.GetArrayFromImage(sitk.ReadImage(str(path)))).astype(np.float32)
    lo, hi = img.min(), img.max()
    img = ((img - lo) / (hi - lo) * 255.0) if hi > lo else np.zeros_like(img)
    return img.astype(np.uint8)


def _find_dir(root, name):
    hits = [p for p in sorted(Path(root).rglob(name)) if p.is_dir()]
    if not hits:
        raise SystemExit(f"no {name}/ folder under {root}; run `python main.py download` or see the README")
    return hits[0]


def prepare_psfhs(root, out):
    """root: any folder holding the unpacked PSFHS data (image_mha/ and label_mha/ at any depth)."""
    import SimpleITK as sitk

    img_dir, lbl_dir = _find_dir(root, "image_mha"), _find_dir(root, "label_mha")
    (out / "psfhs" / "images").mkdir(parents=True, exist_ok=True)
    (out / "psfhs" / "masks").mkdir(parents=True, exist_ok=True)
    rows, small = [], 0
    for img_path in sorted(img_dir.glob("*.mha")):
        img = read_mha_uint8(img_path)
        lbl = _mha_to_2d(sitk.GetArrayFromImage(sitk.ReadImage(str(lbl_dir / img_path.name)))).round().astype(np.int32)
        if lbl.max() > 2:
            raise SystemExit(f"{lbl_dir / img_path.name}: label values {np.unique(lbl).tolist()}, expected "
                             "0 (background), 1 (pubic symphysis) and 2 (fetal head)")
        mask = (lbl == PSFHS_HEAD_LABEL).astype(np.uint8)
        small += int(mask.sum() < 100)
        img_rel, mask_rel = f"psfhs/images/{img_path.stem}.png", f"psfhs/masks/{img_path.stem}.png"
        cv2.imwrite(str(out / img_rel), img)
        cv2.imwrite(str(out / mask_rel), mask * 255)
        rows.append(dict(dataset="psfhs", name=img_path.stem, image=img_rel, mask=mask_rel, height=img.shape[0],
                         width=img.shape[1], spacing_mm=PSFHS_SPACING_MM, hc_ref_mm="", dilations=0))
    print(f"PSFHS: {len(rows)} images" + (f", {small} with a fetal-head mask under 100 pixels" if small else ""))
    return rows


def prepare(raw_root, out_root, hc18=None, psfhs=None):
    """Prepared images, masks and meta.csv in out_root. The datasets are read from raw_root/hc18 and
    raw_root/psfhs unless their folders are given (a Kaggle input, a manual download, ...)."""
    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=True)
    rows = prepare_hc18(hc18 or Path(raw_root) / "hc18", out) + prepare_psfhs(psfhs or Path(raw_root) / "psfhs", out)
    write_meta(rows, out / "meta.csv")
    return rows


def write_meta(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_meta(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["height"], r["width"] = int(r["height"]), int(r["width"])
        r["spacing_mm"] = float(r["spacing_mm"])
        r["hc_ref_mm"] = float(r["hc_ref_mm"]) if r["hc_ref_mm"] not in ("", "nan") else float("nan")
        r["dilations"] = int(r["dilations"])
    return rows
