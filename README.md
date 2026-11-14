# Concrete Crack Detection & Analysis System

An offline desktop application that detects and measures concrete cracks —
microcracks, hairline, fine, and macro — from uploaded photos using a real
trained deep-learning segmentation model, with automatic length/width
measurement, classification, and downloadable inspection reports.

**Runs fully offline.** No internet connection is required once the model is
trained and the local environment is set up — inference, measurement, and
report generation all happen on-device via ONNX Runtime (CPU).

## What this is

- **Model**: U-Net (ResNet34 encoder) trained on 9,696 real image/mask pairs
  from CrackSeg9k + DeepCrack, selected via an empirical architecture/loss/
  preprocessing/augmentation ablation (not a hand-picked guess) — see
  `docs/model_architecture.md` and `config/training_config.json` for the
  actual winning configuration and real held-out metrics (test Dice 0.785,
  IoU 0.646; hairline-crack-specific Dice 0.815).
- **Measurement engine**: real geometry (skeletonization + distance-transform
  width estimation) over the segmentation mask — length, average/max width,
  crack count, density, coverage %, branching, orientation. Verified against
  synthetic shapes of known geometry, not just visually (`tests/unit/test_measurements.py`).
- **Classification**: microcrack / hairline / fine / macro, via configurable
  thresholds (`config/classification_thresholds.yaml`), calibrated to real
  millimetres when you provide a px/mm calibration, or a documented
  pixel-based fallback when you don't.
- **Reports**: CSV, Excel, PDF (with embedded images), and high-resolution
  PNG exports of any view.
- **Dashboard**: a FastAPI backend + React/TypeScript frontend, run locally.

## Project structure

```
backend/          FastAPI app: inference wrapper, measurement engine,
                   classification, report generation, REST API
frontend/          React + TypeScript + Tailwind dashboard
training/          Dataset download/manifest scripts + the Colab training notebook
utils/             Preprocessing/augmentation/dataset code shared between
                   local tooling and the training notebook
datasets/          Raw data (gitignored) + the unified manifest
models/            Trained model weights (ONNX, gitignored — see below)
config/            Classification thresholds, training config (from Colab)
tests/             Unit + integration tests (pytest)
docs/              This documentation
reports/samples/   Real sanity-check outputs generated during development
```

## Quick start

See `docs/installation_guide.md` for full setup. Short version:

```bash
# Python backend
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# Frontend
cd frontend && npm install && cd ..

# Run both (two terminals)
uvicorn backend.main:app --reload --port 8000
cd frontend && npm run dev
```

Then open the frontend dev URL (typically `http://localhost:5173`).

**The trained model is not stored in this repository** (large binary files —
see `.gitignore`). Training happens on Google Colab's free GPU; see
`docs/training_guide.md` for how to run it and where to place the resulting
`model.onnx` / `model.onnx.data` / `training_config.json`.

## Documentation

- `docs/installation_guide.md` — full local setup
- `docs/training_guide.md` — how to run the Colab training notebook
- `docs/datasets.md` — dataset research, selection rationale, real on-disk structure
- `docs/model_architecture.md` — architecture/loss/preprocessing research and the ablation methodology
- `docs/user_guide.md` — using the dashboard
- `docs/architecture.md` — system architecture, data flow, module responsibilities

## Testing

```bash
python -m pytest tests/ -q
```

Unit tests cover preprocessing, augmentation, the dataset manifest/loader,
post-processing, measurement math (against synthetic ground-truth geometry),
classification, and report generation. Integration tests exercise the full
inference pipeline and the complete REST API against the real trained model
and real images.
