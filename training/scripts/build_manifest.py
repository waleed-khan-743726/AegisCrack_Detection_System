"""Build a unified manifest (image path, mask path, source dataset, split) from
the raw downloaded datasets.

CrackSeg9k's actual "Final-Dataset" release (v4, June 2024) ships as:
    Final-Dataset-Vol1/Images/                 <name>.png   (5,413 images)
    Final-Dataset-Vol2/Images/                 <name>.png   (3,746 images)
    Final-Dataset-Vol1/Final_Masks/Masks/      <name>.png   (9,159 masks, shared
                                                              ground truth for
                                                              images from BOTH
                                                              volumes, matched
                                                              by filename)
    Final-Dataset-Vol1/Final_Masks/Heads/      (DINO attention-head features,
                                                 not used here)
There is no train/val/test split file shipped with the dataset (verified by
inspecting the extracted tree — the DeepLab dataloader code in the dataset's
companion GitHub repo describes an older PASCAL-VOC-style ImageSets/ layout
that does not match what's actually inside the released zips), so this script
assigns splits itself via fill_missing_splits() below.

DeepCrack ships as:
    train_img/  train_lab/  test_img/  test_lab/

This script is deliberately tolerant of exactly where these folders land after
extraction (the zips may nest an extra top-level directory) — it searches for
the characteristic folder names rather than assuming a fixed depth.

Output: datasets/manifests/manifest.csv with columns:
    image_path, mask_path, source, split, width, height
and datasets/manifests/manifest_summary.json with per-source/per-split counts.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
MANIFEST_DIR = PROJECT_ROOT / "datasets" / "manifests"


def _relpath(path: Path) -> str:
    """Store manifest paths relative to the project root (forward-slashed) so
    the manifest is portable across machines/OSes (e.g. reused verbatim in the
    Colab training notebook) instead of baking in an absolute local path."""
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _find_dir(root: Path, name: str) -> Path | None:
    if not root.exists():
        return None
    matches = [p for p in root.rglob(name) if p.is_dir()]
    return matches[0] if matches else None


def _find_mask_for(image_path: Path, mask_dir: Path) -> Path | None:
    stem = image_path.stem
    # try exact filename first (CrackSeg9k stores masks under the same
    # filename+extension as the image), then fall back to same-stem/any-ext.
    exact = mask_dir / image_path.name
    if exact.exists():
        return exact
    for ext in IMG_EXTS:
        candidate = mask_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def collect_crackseg9k() -> list[dict]:
    root = RAW_DIR / "crackseg9k" / "extracted"
    mask_dir = _find_dir(root, "Masks")

    if mask_dir is None:
        print(f"[warn] CrackSeg9k Final_Masks/Masks not found under {root} "
              "— has it been downloaded and extracted yet?")
        return []

    # Images are split across Final-Dataset-Vol1/Images and
    # Final-Dataset-Vol2/Images-2 (Dataverse renames the second volume's dir
    # to avoid a name clash on extraction) — pool every directory whose name
    # starts with "Images" rather than assuming a single exact name.
    img_dirs = sorted({p for p in root.rglob("Images*") if p.is_dir()})
    if not img_dirs:
        print(f"[warn] No 'Images*' directories found under {root}")
        return []

    rows = []
    seen_stems: set[str] = set()
    for img_dir in img_dirs:
        for image_path in sorted(img_dir.iterdir()):
            if image_path.suffix.lower() not in IMG_EXTS:
                continue
            if image_path.stem in seen_stems:
                continue  # guard against the same id appearing in both volumes
            mask_path = _find_mask_for(image_path, mask_dir)
            if mask_path is None:
                continue
            seen_stems.add(image_path.stem)
            rows.append(
                {
                    "image_path": _relpath(image_path),
                    "mask_path": _relpath(mask_path),
                    "source": "crackseg9k",
                    "split": "",  # no split shipped with this dataset; assigned below
                }
            )
    return rows


def collect_deepcrack() -> list[dict]:
    root = RAW_DIR / "deepcrack" / "extracted"
    rows = []
    for split_name, img_folder, lab_folder in [
        ("train", "train_img", "train_lab"),
        ("test", "test_img", "test_lab"),
    ]:
        img_dir = _find_dir(root, img_folder)
        mask_dir = _find_dir(root, lab_folder)
        if img_dir is None or mask_dir is None:
            continue
        for image_path in sorted(img_dir.iterdir()):
            if image_path.suffix.lower() not in IMG_EXTS:
                continue
            mask_path = _find_mask_for(image_path, mask_dir)
            if mask_path is None:
                continue
            rows.append(
                {
                    "image_path": _relpath(image_path),
                    "mask_path": _relpath(mask_path),
                    "source": "deepcrack",
                    # DeepCrack's own test split becomes our held-out
                    # fine/hairline validation slice (see docs/datasets.md);
                    # its train split still contributes training examples.
                    "split": "hairline_val" if split_name == "test" else "train",
                }
            )
    return rows


def fill_missing_splits(rows: list[dict], val_frac: float = 0.1, test_frac: float = 0.1) -> None:
    """For any rows without a split assigned by the source dataset itself,
    deterministically assign train/val/test by hashing the image path, so
    re-runs are stable without needing to persist RNG state."""
    import hashlib

    for row in rows:
        if row["split"]:
            continue
        h = int(hashlib.md5(row["image_path"].encode()).hexdigest(), 16)
        frac = (h % 10_000) / 10_000
        if frac < test_frac:
            row["split"] = "test"
        elif frac < test_frac + val_frac:
            row["split"] = "val"
        else:
            row["split"] = "train"


def add_dimensions(rows: list[dict]) -> None:
    for row in rows:
        try:
            with Image.open(PROJECT_ROOT / row["image_path"]) as im:
                row["width"], row["height"] = im.size
        except Exception:
            row["width"], row["height"] = 0, 0


def main() -> None:
    rows = collect_crackseg9k() + collect_deepcrack()
    if not rows:
        raise SystemExit(
            "No image/mask pairs found. Run training/scripts/download_datasets.py first."
        )

    fill_missing_splits(rows)
    add_dimensions(rows)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = MANIFEST_DIR / "manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "mask_path", "source", "split", "width", "height"]
        )
        writer.writeheader()
        writer.writerows(rows)

    summary: dict = {"total": len(rows), "by_source": {}, "by_split": {}}
    for row in rows:
        summary["by_source"].setdefault(row["source"], 0)
        summary["by_source"][row["source"]] += 1
        summary["by_split"].setdefault(row["split"], 0)
        summary["by_split"][row["split"]] += 1

    with open(MANIFEST_DIR / "manifest_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {len(rows)} rows to {manifest_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
