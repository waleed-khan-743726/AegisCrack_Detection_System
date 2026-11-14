# Datasets

## Summary

| Dataset | Role | Images | License |
|---|---|---|---|
| [CrackSeg9k](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/EGIEBY) | Primary training corpus | 9,159 | CC0 1.0 (public domain) |
| [DeepCrack](https://github.com/yhlleo/DeepCrack) | Fine/hairline-crack held-out validation slice | 537 | Non-commercial research/educational use |

Combined unified manifest: **9,696 image/mask pairs** (`datasets/manifests/manifest.csv`,
built by `training/scripts/build_manifest.py`).

## CrackSeg9k

Sharma, Balakrishnan, Kulkarni, Singh, Devunuri, Korlapati. *"CrackSeg9k: A
Collection and Benchmark for Crack Segmentation Datasets and Frameworks."*
ECCV Workshops 2022.

9,255 images (400x400) unifying 10 smaller datasets: Crack500, DeepCrack,
SDNET, CrackTree, GAPs, Volker, Rissbilder, Noncrack, Masonry, Ceramic — with
cleaned, unified pixel-level masks. This is why it's the primary training
corpus rather than any single constituent dataset: it fixes known annotation
problems in the originals (e.g. CrackTree's 1px-wide masks) and gives far more
training diversity than any one source alone. Includes deliberate "noncrack"
negative examples, which helps reduce false-positive predictions on plain
concrete/masonry texture.

**Actual on-disk structure** (verified 2026-07 by extracting the real
archives — differs from the older PASCAL-VOC-style layout described in the
dataset's companion GitHub repo's training code, which was written against an
earlier, unreleased version):

```
Final-Dataset-Vol1/
  Images/                  5,413 images (Rissbilder, Noncrack, DeepCrack, Volker, GAPS subsets)
  Final_Masks/
    Masks/                 9,159 masks — ground truth for images in BOTH volumes, matched by filename
    Heads/                 DINO attention-head features (not used by this project)
Final-Dataset-Vol2/
  Images-2/                3,746 images (Crack500, CrackTree, CFD, Ceramic subsets)
```

No train/val/test split ships with the dataset — `build_manifest.py` assigns
one deterministically (hash of image path) at roughly 80/10/10.

Downloaded via the Harvard Dataverse direct-access API
(`https://dataverse.harvard.edu/api/access/datafile/{id}`), which 303-redirects
to a presigned S3 URL — no account or API token required despite the dataset
page showing a "request access" UI element.

## DeepCrack

Liu, Cao, Wang, Zheng, Zheng. *"DeepCrack: A deep hierarchical feature
learning architecture for crack segmentation."* Neurocomputing 338, 2019.

537 images (544x384) with the most fine-grained, hierarchical crack
annotations of the group. **Use restricted to non-commercial research and
educational purposes** — appropriate for this university project, but not
for redistribution or commercial use. Held out as a dedicated validation
slice (manifest split `hairline_val`, taken from the dataset's own 237-image
test set) specifically to score microcrack/hairline recall, since its
annotations are cleaner at that scale than CrackSeg9k's.

Structure: `train_img/` + `train_lab/` (300 pairs, folded into the `train`
split) and `test_img/` + `test_lab/` (237 pairs, used as `hairline_val`).
Images are `.jpg`, masks `.png`, matched by filename stem.

## Datasets considered and excluded

- **Stone331, Magnetic Tile Defect datasets**: industrial surface-defect
  datasets (marble/tile/magnetic material), a different visual domain from
  concrete cracks. Including them risks negative transfer rather than benefit.
- **SDNET2018**: patch-level crack/no-crack *classification* labels only, no
  pixel masks — not usable for segmentation training directly. (Its images are
  already folded into CrackSeg9k's "SDNET" subset with real masks, so nothing
  is lost by not sourcing it separately.)
- **CFD, Crack500, CrackTree200/260, GAPs384** (as standalone downloads):
  already included, re-cleaned, inside CrackSeg9k — no benefit to sourcing
  them again separately.

## Reproducing

```bash
python training/scripts/download_datasets.py   # ~2.7GB, resumable
python training/scripts/build_manifest.py       # writes datasets/manifests/manifest.csv
```
