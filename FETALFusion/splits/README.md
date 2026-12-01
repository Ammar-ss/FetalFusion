# Splits

`splits.csv` assigns every image to a split, one row per image with the columns
`dataset,name,split`: `dataset` is `hc18` or `psfhs`, `name` the image file name without its
extension (as in `data/prepared/meta.csv`), and `split` is `train`, `val` or `test`.

`python main.py prepare` uses `splits/splits.csv` when it exists and writes it when it does not
(seed 42, 70/10/20 per dataset; 699/100/200 HC-18 and 951/136/271 PSFHS images, the paper's
counts). Keep the file under version control so every run uses the same split; `--resplit`
makes a new one.

`prepare` also prints the pixel-spacing range of the HC-18 test images. For the split behind
the paper it is 0.055 to 0.308 mm/px with a mean of 0.143 (Section III-A).
