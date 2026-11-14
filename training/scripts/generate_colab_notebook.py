"""Generates training/notebooks/colab_training.ipynb from the cell sources
defined below.

Why generate rather than hand-author the .ipynb: notebook JSON is error-prone
to hand-edit, and keeping the cell source as plain Python strings in this file
means each cell can be diffed, reviewed, and (for the non-GPU-dependent parts)
syntax/logic-checked locally before ever touching a Colab GPU session. Re-run
this script and re-run tests/unit/test_notebook.py after any edit here.

Design notes (see docs/training_guide.md for the full rationale):
  - Self-contained: every cell needed to go from a fresh Colab runtime to an
    exported ONNX model is in this notebook. It does not depend on cloning a
    git repo (this project has no remote) — the preprocessing/augmentation/
    dataset logic is inlined here, mirroring utils/*.py in the main repo.
  - Resumable: every ablation stage caches its result to Google Drive and
    skips recomputation if already present; final training checkpoints every
    epoch so a Colab disconnect doesn't lose progress.
  - Sequential ablation, not full factorial: architecture, then loss, then
    preprocessing, then augmentation, then hyperparameters are each searched
    in turn, holding prior winners fixed. A full factorial sweep across all
    of these axes would be combinatorially infeasible on a free GPU; this is
    the standard practical alternative and is documented as such in the
    notebook itself, not hidden.
"""
from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).resolve().parents[2] / "training" / "notebooks" / "colab_training.ipynb"


def md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


CELLS: list[dict] = []

# ---------------------------------------------------------------------------
# 0. Title & overview
# ---------------------------------------------------------------------------
CELLS.append(md("""
# Concrete Crack Detection — Model Training (Google Colab, free GPU)

Trains the real segmentation model used by the offline desktop application.
Nothing in this notebook is simulated — every metric, checkpoint, and export
comes from actually running the code below against the real CrackSeg9k +
DeepCrack datasets on a GPU.

**Before running:** `Runtime > Change runtime type > T4 GPU`.

**How to run:** `Runtime > Run all`. The whole notebook is resumable — every
ablation stage caches its result to Google Drive and skips recomputation if
you re-run after a disconnect, and final training checkpoints every epoch.

**Expected runtime:** roughly 1.5–3 hours total on a free T4, most of it in
the final training stage. Ablation stages run on a smaller data subset
specifically to keep that part fast (see "Methodology" below).

**Methodology:** architecture, loss function, preprocessing, and augmentation
are each ablated in turn — holding prior winners fixed — rather than as a
full factorial sweep, which would be combinatorially infeasible on a free
GPU. This is a deliberate, documented simplification, not a shortcut taken
silently.

**Output:** at the end, `exports/` in your Google Drive
(`MyDrive/concrete_crack_detection/exports/`) will contain:
- `model.onnx` — the trained model, ready for offline CPU inference
- `training_config.json` — every winning choice (architecture, loss,
  preprocessing, augmentation, hyperparameters) the local app needs to
  reproduce this exact pipeline at inference time
- `metrics.json` — real Dice/IoU/precision/recall on held-out test data
- `training_curves.png` — loss/Dice curves over the final training run

Copy those four files back into the local project (see the last cell for
exact destination paths) to complete Phase 4.
"""))

# ---------------------------------------------------------------------------
# 1. Environment check
# ---------------------------------------------------------------------------
CELLS.append(md("## 1. Environment check"))
CELLS.append(code("""
import torch

assert torch.cuda.is_available(), (
    "No GPU detected. Go to Runtime > Change runtime type > select 'T4 GPU', "
    "then Runtime > Restart session and run this cell again."
)
print("GPU:", torch.cuda.get_device_name(0))
print("torch:", torch.__version__)
"""))

# ---------------------------------------------------------------------------
# 2. Installs
# ---------------------------------------------------------------------------
CELLS.append(md("## 2. Install dependencies\\n\\nPinned to the same versions verified locally against this project's CPU inference stack (see requirements.txt), so training and inference agree on library behavior."))
CELLS.append(code("""
!pip -q install segmentation-models-pytorch==0.5.0 albumentations==2.0.8 onnx==1.19.1 onnxruntime==1.27.0 optuna==4.6.0 tqdm==4.67.1
"""))

# ---------------------------------------------------------------------------
# 3. Drive mount
# ---------------------------------------------------------------------------
CELLS.append(md("""## 3. Mount Google Drive

Used for two things only: persisting checkpoints/results across disconnects,
and the final export. Raw datasets are downloaded to local Colab disk
(`/content/`), not Drive — Drive is far too slow for ~10k small-file reads
during training."""))
CELLS.append(code("""
from google.colab import drive
import os

drive.mount('/content/drive')

DRIVE_DIR = '/content/drive/MyDrive/concrete_crack_detection'
for sub in ['stage_results', 'checkpoints', 'exports', 'tensorboard_logs']:
    os.makedirs(f'{DRIVE_DIR}/{sub}', exist_ok=True)
print('Drive directory ready:', DRIVE_DIR)
"""))

# ---------------------------------------------------------------------------
# 4. Dataset download
# ---------------------------------------------------------------------------
CELLS.append(md("""## 4. Download datasets

Same sources as the local project (see `docs/datasets.md`): CrackSeg9k
(Harvard Dataverse, CC0) and DeepCrack (GitHub, non-commercial research use).
~2.7GB — downloaded fresh here rather than uploaded from your machine,
since Colab's connection is typically much faster than a home upload link."""))
CELLS.append(code("""
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

RAW_DIR = Path('/content/datasets/raw')
CHUNK_SIZE = 1024 * 1024


@dataclass
class DownloadTarget:
    name: str
    url: str
    dest: Path
    md5: str | None = None


TARGETS = [
    DownloadTarget(
        name='CrackSeg9k Vol1',
        url='https://dataverse.harvard.edu/api/access/datafile/10273101',
        dest=RAW_DIR / 'crackseg9k' / 'Final-Dataset-Vol1.zip',
        md5='0ee4b33617db30612184a2700116ba4d',
    ),
    DownloadTarget(
        name='CrackSeg9k Vol2',
        url='https://dataverse.harvard.edu/api/access/datafile/10273100',
        dest=RAW_DIR / 'crackseg9k' / 'Final-Dataset-Vol2.zip',
        md5='d52bccf41c081d74fe50c9feec48ca39',
    ),
    DownloadTarget(
        name='DeepCrack',
        url='https://raw.githubusercontent.com/yhlleo/DeepCrack/master/dataset/DeepCrack.zip',
        dest=RAW_DIR / 'deepcrack' / 'DeepCrack.zip',
        md5=None,
    ),
]


def _md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b''):
            h.update(chunk)
    return h.hexdigest()


def download(target: DownloadTarget) -> None:
    target.dest.parent.mkdir(parents=True, exist_ok=True)
    if target.dest.exists() and (target.md5 is None or _md5sum(target.dest) == target.md5):
        print(f'[skip] {target.name}: already downloaded')
        return
    with requests.get(target.url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get('content-length', 0))
        with open(target.dest, 'wb') as f, tqdm(total=total, unit='B', unit_scale=True, desc=target.name) as bar:
            for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    if target.md5 is not None:
        actual = _md5sum(target.dest)
        assert actual == target.md5, f'{target.name}: MD5 mismatch (expected {target.md5}, got {actual})'
    print(f'[done] {target.name}')


def extract(zip_path: Path, dest_dir: Path) -> None:
    marker = dest_dir / f'.extracted_{zip_path.stem}'
    if marker.exists():
        print(f'[skip] {zip_path.name}: already extracted')
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f'[extract] {zip_path.name} -> {dest_dir}')
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    marker.write_text('ok')


for target in TARGETS:
    download(target)

extract(RAW_DIR / 'crackseg9k' / 'Final-Dataset-Vol1.zip', RAW_DIR / 'crackseg9k' / 'extracted')
extract(RAW_DIR / 'crackseg9k' / 'Final-Dataset-Vol2.zip', RAW_DIR / 'crackseg9k' / 'extracted')
extract(RAW_DIR / 'deepcrack' / 'DeepCrack.zip', RAW_DIR / 'deepcrack' / 'extracted')
print('All datasets ready.')
"""))

# ---------------------------------------------------------------------------
# 5. Manifest
# ---------------------------------------------------------------------------
CELLS.append(md("""## 5. Build the unified manifest

Identical logic to `training/scripts/build_manifest.py` in the local repo —
see `docs/datasets.md` for why the real on-disk layout (`Images/` +
`Final_Masks/Masks/`) differs from the dataset's own example dataloader code,
and why there's no shipped train/val/test split (assigned deterministically
here instead)."""))
CELLS.append(code("""
import csv
import json

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
MANIFEST_DIR = Path('/content/datasets/manifests')
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


def _find_dir(root: Path, name: str) -> Path | None:
    if not root.exists():
        return None
    matches = [p for p in root.rglob(name) if p.is_dir()]
    return matches[0] if matches else None


def _find_mask_for(image_path: Path, mask_dir: Path) -> Path | None:
    exact = mask_dir / image_path.name
    if exact.exists():
        return exact
    for ext in IMG_EXTS:
        candidate = mask_dir / f'{image_path.stem}{ext}'
        if candidate.exists():
            return candidate
    return None


def collect_crackseg9k() -> list[dict]:
    root = RAW_DIR / 'crackseg9k' / 'extracted'
    mask_dir = _find_dir(root, 'Masks')
    if mask_dir is None:
        return []
    img_dirs = sorted({p for p in root.rglob('Images*') if p.is_dir()})
    rows, seen = [], set()
    for img_dir in img_dirs:
        for image_path in sorted(img_dir.iterdir()):
            if image_path.suffix.lower() not in IMG_EXTS or image_path.stem in seen:
                continue
            mask_path = _find_mask_for(image_path, mask_dir)
            if mask_path is None:
                continue
            seen.add(image_path.stem)
            rows.append({'image_path': str(image_path), 'mask_path': str(mask_path), 'source': 'crackseg9k', 'split': ''})
    return rows


def collect_deepcrack() -> list[dict]:
    root = RAW_DIR / 'deepcrack' / 'extracted'
    rows = []
    for split_name, img_folder, lab_folder in [('train', 'train_img', 'train_lab'), ('test', 'test_img', 'test_lab')]:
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
            rows.append({
                'image_path': str(image_path), 'mask_path': str(mask_path), 'source': 'deepcrack',
                'split': 'hairline_val' if split_name == 'test' else 'train',
            })
    return rows


def fill_missing_splits(rows: list[dict], val_frac: float = 0.1, test_frac: float = 0.1) -> None:
    for row in rows:
        if row['split']:
            continue
        h = int(hashlib.md5(row['image_path'].encode()).hexdigest(), 16)
        frac = (h % 10_000) / 10_000
        row['split'] = 'test' if frac < test_frac else ('val' if frac < test_frac + val_frac else 'train')


rows = collect_crackseg9k() + collect_deepcrack()
fill_missing_splits(rows)

manifest_path = MANIFEST_DIR / 'manifest.csv'
with open(manifest_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['image_path', 'mask_path', 'source', 'split'])
    writer.writeheader()
    writer.writerows(rows)

from collections import Counter
print(f'Wrote {len(rows)} rows to {manifest_path}')
print('by_source:', dict(Counter(r['source'] for r in rows)))
print('by_split:', dict(Counter(r['split'] for r in rows)))
assert len(rows) > 9000, f'expected >9000 image/mask pairs, got {len(rows)} — check dataset download/extraction above'
"""))

# ---------------------------------------------------------------------------
# 6. Preprocessing candidates
# ---------------------------------------------------------------------------
CELLS.append(md("""## 6. Preprocessing candidates

Mirrors `utils/preprocessing.py` in the local repo. None of these is assumed
best — Stage 3 below ablates them for real."""))
CELLS.append(code("""
import cv2
import numpy as np


def clahe(image, clip_limit=2.0, tile_grid_size=8):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    l = op.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def illumination_correction(image, kernel_size=51):
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    illumination = cv2.GaussianBlur(y, (kernel_size, kernel_size), 0).astype(np.float32) + 1e-6
    y_corrected = np.clip((y.astype(np.float32) / illumination) * illumination.mean(), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((y_corrected, cr, cb)), cv2.COLOR_YCrCb2BGR)


PIPELINES = {
    'raw': [],
    'clahe_only': [clahe],
    'clahe_bilateral': [bilateral_filter, clahe],
    'illumination_clahe': [illumination_correction, clahe],
}


def apply_pipeline(image, pipeline_name):
    out = image
    for fn in PIPELINES[pipeline_name]:
        out = fn(out)
    return out
"""))

# ---------------------------------------------------------------------------
# 7. Augmentation candidates
# ---------------------------------------------------------------------------
CELLS.append(md("""## 7. Augmentation candidates

Mirrors `utils/augmentation.py`. Stage 4 below ablates these against a
no-augmentation baseline — per the project brief, only kept if it actually
improves validation Dice."""))
CELLS.append(code("""
import albumentations as A

IMAGE_SIZE = 384  # matches CrackSeg9k's native 400x400 closely enough to avoid
                  # throwing away crack detail, while keeping ablation runs fast


def geometric_transforms():
    return [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5, border_mode=0),
        A.RandomResizedCrop(size=(IMAGE_SIZE, IMAGE_SIZE), scale=(0.7, 1.0), p=0.3),
        A.Perspective(scale=(0.02, 0.08), p=0.2),
        A.ElasticTransform(alpha=1, sigma=30, p=0.15),
    ]


def photometric_transforms():
    return [
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.2),
        A.MotionBlur(blur_limit=5, p=0.15),
        A.RandomShadow(p=0.15),
    ]


AUG_POLICIES = {
    'none': [],
    'geometric_only': geometric_transforms(),
    'standard': geometric_transforms() + photometric_transforms()[:2],
    'full': geometric_transforms() + photometric_transforms(),
}


def get_policy(name):
    return A.Compose(list(AUG_POLICIES[name]) + [A.Resize(height=IMAGE_SIZE, width=IMAGE_SIZE)])
"""))

# ---------------------------------------------------------------------------
# 8. Dataset class
# ---------------------------------------------------------------------------
CELLS.append(md("""## 8. Dataset class

Mirrors `utils/dataset.py` (`IMAGE_SIZE` was defined in the previous cell)."""))
CELLS.append(code("""
import random

import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CrackSegmentationDataset(Dataset):
    def __init__(self, rows, preprocessing='raw', augmentation='none', mixup_prob=0.0, mixup_alpha=0.2):
        if not rows:
            raise ValueError('empty row list passed to CrackSegmentationDataset')
        self.rows = rows
        self.preprocessing = preprocessing
        self.augment = get_policy(augmentation)
        self.mixup_prob = mixup_prob
        self.mixup_alpha = mixup_alpha

    def __len__(self):
        return len(self.rows)

    def _load_pair(self, index):
        row = self.rows[index]
        image = cv2.imread(row['image_path'], cv2.IMREAD_COLOR)
        mask = cv2.imread(row['mask_path'], cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(row['image_path'] if image is None else row['mask_path'])
        image = apply_pipeline(image, self.preprocessing)
        augmented = self.augment(image=image, mask=mask)
        image, mask = augmented['image'], augmented['mask']
        mask = (mask > 0).astype(np.float32)
        return image, mask

    def __getitem__(self, index):
        image, mask = self._load_pair(index)
        if self.mixup_prob > 0 and random.random() < self.mixup_prob and len(self.rows) > 1:
            other_image, other_mask = self._load_pair(random.randrange(len(self.rows)))
            lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
            image = (lam * image.astype(np.float32) + (1 - lam) * other_image.astype(np.float32)).astype(np.uint8)
            mask = np.maximum(mask, other_mask)
        image = image.astype(np.float32) / 255.0
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        return {'image': image_tensor, 'mask': mask_tensor}
"""))

# ---------------------------------------------------------------------------
# 9. Row splits (subset for ablation, full for final training)
# ---------------------------------------------------------------------------
CELLS.append(md("""## 9. Train/val/test row lists

Ablation stages (6–10) run on a deterministic **subset** to keep the search
fast; final training (stage 11) uses the **full** dataset. Using the same
seed for subset sampling means every ablation stage is compared on identical
data."""))
CELLS.append(code("""
def load_manifest_rows(split=None):
    with open(manifest_path, newline='') as f:
        all_rows = list(csv.DictReader(f))
    return [r for r in all_rows if split is None or r['split'] == split]


full_train_rows = load_manifest_rows('train')
full_val_rows = load_manifest_rows('val')
test_rows = load_manifest_rows('test')
hairline_val_rows = load_manifest_rows('hairline_val')

_rng = random.Random(42)
SUBSET_TRAIN_SIZE, SUBSET_VAL_SIZE = 2000, 400
subset_train_rows = _rng.sample(full_train_rows, min(SUBSET_TRAIN_SIZE, len(full_train_rows)))
subset_val_rows = _rng.sample(full_val_rows, min(SUBSET_VAL_SIZE, len(full_val_rows)))

print(f'full train={len(full_train_rows)} val={len(full_val_rows)} test={len(test_rows)} hairline_val={len(hairline_val_rows)}')
print(f'subset train={len(subset_train_rows)} val={len(subset_val_rows)}')
"""))

# ---------------------------------------------------------------------------
# 10. Training infrastructure: models, losses, optimizers, metrics
# ---------------------------------------------------------------------------
CELLS.append(md("""## 10. Training building blocks

Architecture, loss, optimizer, and scheduler factories, plus the metrics
function. Verified locally on CPU with synthetic tensors before being placed
here (forward pass shapes, backward+step for every loss, ONNX export parity)
— see the project's Phase 3 handoff notes for that verification."""))
CELLS.append(code("""
import segmentation_models_pytorch as smp
from segmentation_models_pytorch import metrics as smp_metrics
from segmentation_models_pytorch.losses import DiceLoss, FocalLoss, TverskyLoss, LovaszLoss, SoftBCEWithLogitsLoss

DEVICE = torch.device('cuda')

ARCHITECTURES = {
    'unet_resnet34': dict(cls_name='Unet', encoder_name='resnet34', attention=None),
    'unet_effb0_scse': dict(cls_name='Unet', encoder_name='efficientnet-b0', attention='scse'),
    'deeplabv3plus_resnet50': dict(cls_name='DeepLabV3Plus', encoder_name='resnet50', attention=None),
}


def build_model(arch_key):
    cfg = ARCHITECTURES[arch_key]
    common = dict(encoder_name=cfg['encoder_name'], encoder_weights='imagenet', in_channels=3, classes=1)
    if cfg['cls_name'] == 'Unet':
        return smp.Unet(decoder_attention_type=cfg['attention'], **common)
    elif cfg['cls_name'] == 'DeepLabV3Plus':
        return smp.DeepLabV3Plus(**common)
    raise ValueError(arch_key)


class ComboDiceBCE(torch.nn.Module):
    \"\"\"'Hybrid loss' candidate: equal-weighted Dice + BCE, combining
    Dice's direct overlap optimization with BCE's stable per-pixel gradient
    (Dice alone can plateau early when predictions start near-empty, which
    is common for a task this class-imbalanced).\"\"\"

    def __init__(self):
        super().__init__()
        self.dice = DiceLoss(mode='binary')
        self.bce = SoftBCEWithLogitsLoss()

    def forward(self, logits, target):
        return 0.5 * self.dice(logits, target) + 0.5 * self.bce(logits, target)


LOSSES = {
    'dice': lambda: DiceLoss(mode='binary'),
    'bce': lambda: SoftBCEWithLogitsLoss(),
    'focal': lambda: FocalLoss(mode='binary'),
    'tversky': lambda: TverskyLoss(mode='binary', alpha=0.3, beta=0.7),  # weighted toward recall — helps thin structures
    'lovasz': lambda: LovaszLoss(mode='binary'),
    'combo_dice_bce': lambda: ComboDiceBCE(),
}


def build_optimizer(model, name, lr, weight_decay):
    if name == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif name == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9, nesterov=True)
    raise ValueError(name)


def build_scheduler(optimizer, name, epochs):
    if name == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif name == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    tps, fps, fns, tns = [], [], [], []
    for batch in loader:
        images = batch['image'].to(DEVICE)
        masks = batch['mask'].to(DEVICE).long()
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(images)
        preds = (torch.sigmoid(logits.float()) > 0.5).long()
        tp, fp, fn, tn = smp_metrics.get_stats(preds, masks, mode='binary')
        tps.append(tp); fps.append(fp); fns.append(fn); tns.append(tn)
    tp, fp, fn, tn = torch.cat(tps), torch.cat(fps), torch.cat(fns), torch.cat(tns)
    return {
        'dice': smp_metrics.f1_score(tp, fp, fn, tn, reduction='micro').item(),
        'iou': smp_metrics.iou_score(tp, fp, fn, tn, reduction='micro').item(),
        'precision': smp_metrics.precision(tp, fp, fn, tn, reduction='micro').item(),
        'recall': smp_metrics.recall(tp, fp, fn, tn, reduction='micro').item(),
    }
"""))

# ---------------------------------------------------------------------------
# 11. Core training loop
# ---------------------------------------------------------------------------
CELLS.append(md("""## 11. Core training function

Used by every stage below (bake-off, ablations, HPO, and final training) so
there's exactly one training loop implementation to trust. Supports mixed
precision, gradient clipping, and — when given checkpoint paths — automatic
resume from a Colab disconnect."""))
CELLS.append(code("""
import time

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


def train_one_config(
    architecture, loss_name, preprocessing_name, augmentation_name,
    lr, weight_decay, optimizer_name, scheduler_name, batch_size,
    epochs, train_rows, val_rows,
    patience=None, mixup_prob=0.0,
    best_checkpoint_path=None, last_checkpoint_path=None,
    log_dir=None, verbose=True,
):
    train_ds = CrackSegmentationDataset(train_rows, preprocessing=preprocessing_name, augmentation=augmentation_name, mixup_prob=mixup_prob)
    val_ds = CrackSegmentationDataset(val_rows, preprocessing=preprocessing_name, augmentation='none')
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(architecture).to(DEVICE)
    loss_fn = LOSSES[loss_name]().to(DEVICE)
    optimizer = build_optimizer(model, optimizer_name, lr, weight_decay)
    scheduler = build_scheduler(optimizer, scheduler_name, epochs)
    scaler = torch.amp.GradScaler('cuda')

    start_epoch, best_val_dice, patience_counter, history = 0, -1.0, 0, []

    if last_checkpoint_path is not None and Path(last_checkpoint_path).exists():
        ckpt = torch.load(last_checkpoint_path, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scheduler.load_state_dict(ckpt['scheduler_state'])
        start_epoch = ckpt['epoch'] + 1
        best_val_dice = ckpt['best_val_dice']
        patience_counter = ckpt.get('patience_counter', 0)
        history = ckpt.get('history', [])
        if verbose:
            print(f'Resumed from epoch {start_epoch} (best_val_dice so far = {best_val_dice:.4f})')

    writer = SummaryWriter(log_dir) if log_dir else None
    stopped_early = False

    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss = 0.0
        t0 = time.time()
        for batch in train_loader:
            images = batch['image'].to(DEVICE, non_blocking=True)
            masks = batch['mask'].to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                logits = model(images)
                loss = loss_fn(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)
        train_loss = running_loss / len(train_ds)

        val_metrics = evaluate(model, val_loader)
        scheduler.step(val_metrics['dice']) if scheduler_name == 'plateau' else scheduler.step()

        epoch_time = time.time() - t0
        history.append({'epoch': epoch, 'train_loss': train_loss, 'epoch_time_sec': epoch_time,
                         **{f'val_{k}': v for k, v in val_metrics.items()}})
        if writer:
            writer.add_scalar('loss/train', train_loss, epoch)
            for k, v in val_metrics.items():
                writer.add_scalar(f'val/{k}', v, epoch)

        improved = val_metrics['dice'] > best_val_dice
        best_val_dice = max(best_val_dice, val_metrics['dice'])
        patience_counter = 0 if improved else patience_counter + 1

        if verbose:
            marker = ' *' if improved else ''
            print(f"epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  "
                  f"val_dice={val_metrics['dice']:.4f}  val_iou={val_metrics['iou']:.4f}  "
                  f"({epoch_time:.0f}s){marker}")

        if last_checkpoint_path is not None:
            ckpt = {
                'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(), 'epoch': epoch,
                'best_val_dice': best_val_dice, 'patience_counter': patience_counter, 'history': history,
                'config': dict(architecture=architecture, loss_name=loss_name, preprocessing_name=preprocessing_name,
                                augmentation_name=augmentation_name, lr=lr, weight_decay=weight_decay,
                                optimizer_name=optimizer_name, scheduler_name=scheduler_name, batch_size=batch_size),
            }
            torch.save(ckpt, last_checkpoint_path)
            if improved and best_checkpoint_path is not None:
                torch.save(ckpt, best_checkpoint_path)

        if patience is not None and patience_counter >= patience:
            if verbose:
                print(f'Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)')
            stopped_early = True
            break

    if writer:
        writer.close()

    return {'best_val_dice': best_val_dice, 'history': history, 'stopped_early': stopped_early}
"""))

# ---------------------------------------------------------------------------
# 12. Stage cache helpers
# ---------------------------------------------------------------------------
CELLS.append(code("""
def load_stage_cache(name):
    path = f'{DRIVE_DIR}/stage_results/{name}.json'
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def save_stage_cache(name, data):
    path = f'{DRIVE_DIR}/stage_results/{name}.json'
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f'[cached] {path}')
"""))

# ---------------------------------------------------------------------------
# Stage 1: architecture bake-off
# ---------------------------------------------------------------------------
CELLS.append(md("""## Stage 1 — Architecture bake-off

Compares three real candidates from the project's literature review
(`docs/model_architecture.md`): a plain U-Net baseline, a U-Net with an SCSE
attention decoder (the "attention U-Net" candidate), and DeepLabV3+. Fixed
default hyperparameters, short runs, on the subset — this stage only decides
*architecture*, everything else is ablated afterward holding this winner
fixed."""))
CELLS.append(code("""
ABLATION_EPOCHS = 5
DEFAULT_LR, DEFAULT_WD = 1e-4, 1e-4
DEFAULT_OPTIMIZER, DEFAULT_SCHEDULER, DEFAULT_BATCH_SIZE = 'adamw', 'cosine', 16

stage1 = load_stage_cache('architecture_bakeoff')
if stage1 is None:
    results = {}
    for arch_key in ARCHITECTURES:
        print(f'\\n=== architecture: {arch_key} ===')
        result = train_one_config(
            architecture=arch_key, loss_name='dice', preprocessing_name='clahe_only', augmentation_name='standard',
            lr=DEFAULT_LR, weight_decay=DEFAULT_WD, optimizer_name=DEFAULT_OPTIMIZER, scheduler_name=DEFAULT_SCHEDULER,
            batch_size=DEFAULT_BATCH_SIZE, epochs=ABLATION_EPOCHS,
            train_rows=subset_train_rows, val_rows=subset_val_rows,
        )
        results[arch_key] = result['best_val_dice']
    winner = max(results, key=results.get)
    stage1 = {'results': results, 'winner': winner}
    save_stage_cache('architecture_bakeoff', stage1)
else:
    print('Loaded cached result.')

WINNING_ARCHITECTURE = stage1['winner']
print('\\nArchitecture bake-off results:', json.dumps(stage1['results'], indent=2))
print('Winner:', WINNING_ARCHITECTURE)
"""))

# ---------------------------------------------------------------------------
# Stage 2: loss ablation
# ---------------------------------------------------------------------------
CELLS.append(md("""## Stage 2 — Loss function ablation

Covers the brief's requested comparison set: Dice, Cross-Entropy (as binary
BCE), Focal, Tversky, Lovasz, and a Dice+BCE hybrid/combo loss. Uses the
winning architecture from Stage 1."""))
CELLS.append(code("""
stage2 = load_stage_cache('loss_ablation')
if stage2 is None:
    results = {}
    for loss_name in LOSSES:
        print(f'\\n=== loss: {loss_name} ===')
        result = train_one_config(
            architecture=WINNING_ARCHITECTURE, loss_name=loss_name, preprocessing_name='clahe_only', augmentation_name='standard',
            lr=DEFAULT_LR, weight_decay=DEFAULT_WD, optimizer_name=DEFAULT_OPTIMIZER, scheduler_name=DEFAULT_SCHEDULER,
            batch_size=DEFAULT_BATCH_SIZE, epochs=ABLATION_EPOCHS,
            train_rows=subset_train_rows, val_rows=subset_val_rows,
        )
        results[loss_name] = result['best_val_dice']
    winner = max(results, key=results.get)
    stage2 = {'results': results, 'winner': winner}
    save_stage_cache('loss_ablation', stage2)
else:
    print('Loaded cached result.')

WINNING_LOSS = stage2['winner']
print('\\nLoss ablation results:', json.dumps(stage2['results'], indent=2))
print('Winner:', WINNING_LOSS)
"""))

# ---------------------------------------------------------------------------
# Stage 3: preprocessing ablation
# ---------------------------------------------------------------------------
CELLS.append(md("""## Stage 3 — Preprocessing ablation

Compares CLAHE, bilateral+CLAHE, and illumination-correction+CLAHE against a
raw (no preprocessing) baseline, using the winning architecture and loss."""))
CELLS.append(code("""
stage3 = load_stage_cache('preprocessing_ablation')
if stage3 is None:
    results = {}
    for prep_name in PIPELINES:
        print(f'\\n=== preprocessing: {prep_name} ===')
        result = train_one_config(
            architecture=WINNING_ARCHITECTURE, loss_name=WINNING_LOSS, preprocessing_name=prep_name, augmentation_name='standard',
            lr=DEFAULT_LR, weight_decay=DEFAULT_WD, optimizer_name=DEFAULT_OPTIMIZER, scheduler_name=DEFAULT_SCHEDULER,
            batch_size=DEFAULT_BATCH_SIZE, epochs=ABLATION_EPOCHS,
            train_rows=subset_train_rows, val_rows=subset_val_rows,
        )
        results[prep_name] = result['best_val_dice']
    winner = max(results, key=results.get)
    stage3 = {'results': results, 'winner': winner}
    save_stage_cache('preprocessing_ablation', stage3)
else:
    print('Loaded cached result.')

WINNING_PREPROCESSING = stage3['winner']
print('\\nPreprocessing ablation results:', json.dumps(stage3['results'], indent=2))
print('Winner:', WINNING_PREPROCESSING)
"""))

# ---------------------------------------------------------------------------
# Stage 4: augmentation ablation
# ---------------------------------------------------------------------------
CELLS.append(md("""## Stage 4 — Augmentation ablation

Compares no augmentation, geometric-only, the standard policy, and the full
policy (geometric + photometric) — kept only if it beats the no-augmentation
baseline, per the brief."""))
CELLS.append(code("""
stage4 = load_stage_cache('augmentation_ablation')
if stage4 is None:
    results = {}
    for aug_name in AUG_POLICIES:
        print(f'\\n=== augmentation: {aug_name} ===')
        result = train_one_config(
            architecture=WINNING_ARCHITECTURE, loss_name=WINNING_LOSS, preprocessing_name=WINNING_PREPROCESSING, augmentation_name=aug_name,
            lr=DEFAULT_LR, weight_decay=DEFAULT_WD, optimizer_name=DEFAULT_OPTIMIZER, scheduler_name=DEFAULT_SCHEDULER,
            batch_size=DEFAULT_BATCH_SIZE, epochs=ABLATION_EPOCHS,
            train_rows=subset_train_rows, val_rows=subset_val_rows,
        )
        results[aug_name] = result['best_val_dice']
    winner = max(results, key=results.get)
    stage4 = {'results': results, 'winner': winner}
    save_stage_cache('augmentation_ablation', stage4)
else:
    print('Loaded cached result.')

WINNING_AUGMENTATION = stage4['winner']
print('\\nAugmentation ablation results:', json.dumps(stage4['results'], indent=2))
print('Winner:', WINNING_AUGMENTATION)
if WINNING_AUGMENTATION == 'none':
    print('NOTE: no augmentation policy beat the no-augmentation baseline on this subset.')
"""))

# ---------------------------------------------------------------------------
# Stage 5: hyperparameter search (Optuna, TPE)
# ---------------------------------------------------------------------------
CELLS.append(md("""## Stage 5 — Hyperparameter search (Optuna, Bayesian TPE)

Searches learning rate, weight decay, optimizer, scheduler, and batch size
around the winning architecture/loss/preprocessing/augmentation from Stages
1–4."""))
CELLS.append(code("""
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
HPO_EPOCHS, HPO_TRIALS = 5, 10

stage5 = load_stage_cache('hpo_search')
if stage5 is None:
    def objective(trial):
        lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
        optimizer_name = trial.suggest_categorical('optimizer_name', ['adamw', 'sgd'])
        scheduler_name = trial.suggest_categorical('scheduler_name', ['cosine', 'plateau'])
        batch_size = trial.suggest_categorical('batch_size', [8, 16, 24])
        result = train_one_config(
            architecture=WINNING_ARCHITECTURE, loss_name=WINNING_LOSS,
            preprocessing_name=WINNING_PREPROCESSING, augmentation_name=WINNING_AUGMENTATION,
            lr=lr, weight_decay=weight_decay, optimizer_name=optimizer_name, scheduler_name=scheduler_name,
            batch_size=batch_size, epochs=HPO_EPOCHS,
            train_rows=subset_train_rows, val_rows=subset_val_rows, verbose=False,
        )
        return result['best_val_dice']

    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=HPO_TRIALS, show_progress_bar=True)

    stage5 = {'best_params': study.best_params, 'best_val_dice': study.best_value,
               'all_trials': [{'params': t.params, 'value': t.value} for t in study.trials]}
    save_stage_cache('hpo_search', stage5)
else:
    print('Loaded cached result.')

BEST_HPARAMS = stage5['best_params']
print('\\nBest hyperparameters:', json.dumps(BEST_HPARAMS, indent=2))
print('Best subset val dice during search:', stage5['best_val_dice'])
"""))

# ---------------------------------------------------------------------------
# Stage 6: final training on the full dataset
# ---------------------------------------------------------------------------
CELLS.append(md("""## Stage 6 — Final training (full dataset)

Trains the winning configuration from Stages 1–5 on the **full** training
set, with early stopping, checkpointing every epoch to Drive (so a Colab
disconnect just means re-running this cell to resume), mixed precision, and
gradient clipping. This is the model that actually gets exported."""))
CELLS.append(code("""
FINAL_MAX_EPOCHS = 60
FINAL_PATIENCE = 10

best_ckpt_path = f'{DRIVE_DIR}/checkpoints/final_best.pt'
last_ckpt_path = f'{DRIVE_DIR}/checkpoints/final_last.pt'
tb_log_dir = f'{DRIVE_DIR}/tensorboard_logs/final_run'

print('Final training configuration:')
print(json.dumps({
    'architecture': WINNING_ARCHITECTURE, 'loss': WINNING_LOSS,
    'preprocessing': WINNING_PREPROCESSING, 'augmentation': WINNING_AUGMENTATION,
    **BEST_HPARAMS,
}, indent=2))

final_result = train_one_config(
    architecture=WINNING_ARCHITECTURE, loss_name=WINNING_LOSS,
    preprocessing_name=WINNING_PREPROCESSING, augmentation_name=WINNING_AUGMENTATION,
    lr=BEST_HPARAMS['lr'], weight_decay=BEST_HPARAMS['weight_decay'],
    optimizer_name=BEST_HPARAMS['optimizer_name'], scheduler_name=BEST_HPARAMS['scheduler_name'],
    batch_size=BEST_HPARAMS['batch_size'], epochs=FINAL_MAX_EPOCHS,
    train_rows=full_train_rows, val_rows=full_val_rows,
    patience=FINAL_PATIENCE,
    best_checkpoint_path=best_ckpt_path, last_checkpoint_path=last_ckpt_path,
    log_dir=tb_log_dir,
)

print('\\nFinal training done.')
print('Best full-dataset val dice:', final_result['best_val_dice'])
print('Stopped early:', final_result['stopped_early'])
"""))

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
CELLS.append(md("""## Evaluation on held-out test data

Loads the best checkpoint and scores it on two separate held-out sets: the
general `test` split, and the `hairline_val` split (DeepCrack's own test set)
specifically to report fine/hairline-crack performance, since that's a named
requirement of this project and aggregate metrics alone could hide weak
performance on the thinnest cracks."""))
CELLS.append(code("""
best_ckpt = torch.load(best_ckpt_path, map_location=DEVICE)
final_model = build_model(WINNING_ARCHITECTURE).to(DEVICE)
final_model.load_state_dict(best_ckpt['model_state'])
final_model.eval()
print(f\"Loaded best checkpoint from epoch {best_ckpt['epoch']+1}, val_dice={best_ckpt['best_val_dice']:.4f}\")

test_ds = CrackSegmentationDataset(test_rows, preprocessing=WINNING_PREPROCESSING, augmentation='none')
hairline_ds = CrackSegmentationDataset(hairline_val_rows, preprocessing=WINNING_PREPROCESSING, augmentation='none')
test_loader = DataLoader(test_ds, batch_size=BEST_HPARAMS['batch_size'], shuffle=False, num_workers=2)
hairline_loader = DataLoader(hairline_ds, batch_size=BEST_HPARAMS['batch_size'], shuffle=False, num_workers=2)

test_metrics = evaluate(final_model, test_loader)
hairline_metrics = evaluate(final_model, hairline_loader)

metrics_report = {
    'test_split': test_metrics,
    'hairline_val_split': hairline_metrics,
    'best_epoch': best_ckpt['epoch'] + 1,
    'full_dataset_best_val_dice': final_result['best_val_dice'],
}
print(json.dumps(metrics_report, indent=2))

with open(f'{DRIVE_DIR}/exports/metrics.json', 'w') as f:
    json.dump(metrics_report, f, indent=2)
"""))

# ---------------------------------------------------------------------------
# Training curves plot
# ---------------------------------------------------------------------------
CELLS.append(md("## Training curves"))
CELLS.append(code("""
import matplotlib.pyplot as plt

history = final_result['history']
epochs_x = [h['epoch'] + 1 for h in history]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(epochs_x, [h['train_loss'] for h in history], label='train loss')
axes[0].set_xlabel('epoch'); axes[0].set_ylabel('loss'); axes[0].set_title('Training loss'); axes[0].legend()

axes[1].plot(epochs_x, [h['val_dice'] for h in history], label='val dice')
axes[1].plot(epochs_x, [h['val_iou'] for h in history], label='val IoU')
axes[1].set_xlabel('epoch'); axes[1].set_ylabel('score'); axes[1].set_title('Validation metrics'); axes[1].legend()

plt.tight_layout()
plt.savefig(f'{DRIVE_DIR}/exports/training_curves.png', dpi=150)
plt.show()
"""))

# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------
CELLS.append(md("""## Export to ONNX (for offline CPU inference)

Exports the best checkpoint to ONNX and verifies numerical parity against the
original PyTorch model on a real batch from the test set — not just that
export succeeds, but that it produces the same predictions."""))
CELLS.append(code("""
import onnxruntime as ort

onnx_path = f'{DRIVE_DIR}/exports/model.onnx'
final_model.eval()

sample_batch = next(iter(test_loader))
sample_images = sample_batch['image'].to(DEVICE)

with torch.no_grad():
    torch_out = final_model(sample_images).cpu().numpy()

torch.onnx.export(
    final_model, sample_images[:1], onnx_path,
    input_names=['image'], output_names=['mask_logits'],
    dynamic_axes={'image': {0: 'batch'}, 'mask_logits': {0: 'batch'}},
    opset_version=18,
)

sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
onnx_out = sess.run(None, {'image': sample_images.cpu().numpy()})[0]

max_diff = float(np.abs(torch_out - onnx_out).max())
print('Max abs diff between PyTorch and ONNX outputs on a real batch:', max_diff)
assert max_diff < 1e-2, 'ONNX export failed parity check — do not ship this export'
print('ONNX export verified: predictions match PyTorch to within tolerance.')
print('Saved to', onnx_path)
"""))

# ---------------------------------------------------------------------------
# training_config.json export
# ---------------------------------------------------------------------------
CELLS.append(md("""## Write training_config.json

The local inference backend (Phase 4) reads this file to reproduce the exact
preprocessing/normalization pipeline this model was trained with — the
winning choices from every ablation stage, not hardcoded assumptions."""))
CELLS.append(code("""
training_config = {
    'architecture': WINNING_ARCHITECTURE,
    'architecture_details': ARCHITECTURES[WINNING_ARCHITECTURE],
    'loss': WINNING_LOSS,
    'preprocessing_pipeline': WINNING_PREPROCESSING,
    'augmentation_policy': WINNING_AUGMENTATION,
    'hyperparameters': BEST_HPARAMS,
    'image_size': IMAGE_SIZE,
    'normalization': {'mean': IMAGENET_MEAN.tolist(), 'std': IMAGENET_STD.tolist()},
    'ablation_results': {
        'architecture_bakeoff': stage1['results'],
        'loss_ablation': stage2['results'],
        'preprocessing_ablation': stage3['results'],
        'augmentation_ablation': stage4['results'],
    },
    'final_metrics': metrics_report,
    'trained_on': {
        'train_images': len(full_train_rows),
        'val_images': len(full_val_rows),
        'test_images': len(test_rows),
        'hairline_val_images': len(hairline_val_rows),
    },
}

with open(f'{DRIVE_DIR}/exports/training_config.json', 'w') as f:
    json.dump(training_config, f, indent=2)

print(json.dumps(training_config, indent=2))
"""))

# ---------------------------------------------------------------------------
# Final instructions
# ---------------------------------------------------------------------------
CELLS.append(md("""## Done — bringing results back to the local project

Download these four files from `MyDrive/concrete_crack_detection/exports/`
and place them at these exact paths in the local project
(`D:\\\\Machine_learning_project\\\\`):

| Drive file | Local destination |
|---|---|
| `exports/model.onnx` | `models/onnx/crack_segmentation.onnx` |
| `exports/training_config.json` | `config/training_config.json` |
| `exports/metrics.json` | `docs/training_metrics.json` |
| `exports/training_curves.png` | `docs/training_curves.png` |

Once those are in place, Phase 4 (offline inference + measurement engine) can
load a real trained model instead of being blocked."""))


def build_notebook() -> dict:
    return {
        "cells": CELLS,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4", "name": "colab_training.ipynb"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1)
    print(f"Wrote {len(CELLS)} cells to {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()

