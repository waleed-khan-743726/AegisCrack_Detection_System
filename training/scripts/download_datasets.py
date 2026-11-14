"""Download the raw datasets used to train the crack segmentation model.

Sources (see docs/datasets.md for the full research rationale):
  - CrackSeg9k (Harvard Dataverse, doi:10.7910/DVN/EGIEBY, CC0 1.0): the primary
    training corpus. 9,255 images at 400x400, unifying Crack500, DeepCrack,
    SDNET, CrackTree, GAPs, Volker, Rissbilder, Noncrack, Masonry, Ceramic,
    with a PASCAL-VOC-style layout (JPEGImages/, SegmentationClass/, ImageSets/).
  - DeepCrack (github.com/yhlleo/DeepCrack, non-commercial research/educational
    use): held out separately as a fine/hairline-crack validation slice, since
    its annotations are the most fine-grained of the group.

Downloads are resumable (HTTP Range requests) since the CrackSeg9k archives are
~1.2-1.5GB each. Re-running this script skips files that are already complete.
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

RAW_DIR = Path(__file__).resolve().parents[2] / "datasets" / "raw"

CHUNK_SIZE = 1024 * 1024  # 1MB


@dataclass
class DownloadTarget:
    name: str
    url: str
    dest: Path
    md5: str | None = None


TARGETS = [
    DownloadTarget(
        name="CrackSeg9k Vol1 (images+masks+split)",
        url="https://dataverse.harvard.edu/api/access/datafile/10273101",
        dest=RAW_DIR / "crackseg9k" / "Final-Dataset-Vol1.zip",
        md5="0ee4b33617db30612184a2700116ba4d",
    ),
    DownloadTarget(
        name="CrackSeg9k Vol2 (remaining images)",
        url="https://dataverse.harvard.edu/api/access/datafile/10273100",
        dest=RAW_DIR / "crackseg9k" / "Final-Dataset-Vol2.zip",
        md5="d52bccf41c081d74fe50c9feec48ca39",
    ),
    DownloadTarget(
        name="DeepCrack (fine/hairline validation slice)",
        url="https://raw.githubusercontent.com/yhlleo/DeepCrack/master/dataset/DeepCrack.zip",
        dest=RAW_DIR / "deepcrack" / "DeepCrack.zip",
        md5=None,
    ),
]


def _md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def download(target: DownloadTarget) -> None:
    target.dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.dest.with_suffix(target.dest.suffix + ".part")

    if target.dest.exists():
        if target.md5 is None or _md5sum(target.dest) == target.md5:
            print(f"[skip] {target.name}: already downloaded and verified")
            return
        print(f"[warn] {target.name}: checksum mismatch, re-downloading")
        target.dest.unlink()

    resume_from = tmp_path.stat().st_size if tmp_path.exists() else 0
    headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}

    with requests.get(target.url, headers=headers, stream=True, timeout=60) as r:
        if resume_from and r.status_code == 200:
            # server ignored the Range request; start over
            resume_from = 0
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) + resume_from
        mode = "ab" if resume_from else "wb"
        with open(tmp_path, mode) as f, tqdm(
            total=total,
            initial=resume_from,
            unit="B",
            unit_scale=True,
            desc=target.name,
        ) as bar:
            for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

    if target.md5 is not None:
        actual = _md5sum(tmp_path)
        if actual != target.md5:
            raise RuntimeError(
                f"{target.name}: MD5 mismatch after download "
                f"(expected {target.md5}, got {actual})"
            )
    tmp_path.rename(target.dest)
    print(f"[done] {target.name} -> {target.dest}")


def extract(zip_path: Path, dest_dir: Path) -> None:
    # Marker is per zip file, not per destination directory: multiple zips
    # (e.g. CrackSeg9k's Vol1/Vol2) can share one dest_dir, and each needs to
    # be extracted independently rather than short-circuiting on the first.
    marker = dest_dir / f".extracted_{zip_path.stem}"
    if marker.exists():
        print(f"[skip] {zip_path.name}: already extracted")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {zip_path.name} -> {dest_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    marker.write_text("ok")


def main() -> None:
    for target in TARGETS:
        download(target)

    extract(RAW_DIR / "crackseg9k" / "Final-Dataset-Vol1.zip", RAW_DIR / "crackseg9k" / "extracted")
    extract(RAW_DIR / "crackseg9k" / "Final-Dataset-Vol2.zip", RAW_DIR / "crackseg9k" / "extracted")
    extract(RAW_DIR / "deepcrack" / "DeepCrack.zip", RAW_DIR / "deepcrack" / "extracted")

    print("\nAll datasets downloaded and extracted.")


if __name__ == "__main__":
    sys.exit(main())
