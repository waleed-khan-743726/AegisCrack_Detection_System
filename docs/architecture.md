# System Architecture

## Overview

```
                    ┌─────────────────────────────────────────┐
  Google Colab      │  training/notebooks/colab_training.ipynb │
  (GPU, one-time)    │  downloads data → trains → exports ONNX  │
                    └──────────────────┬────────────────────────┘
                                       │  model.onnx + model.onnx.data
                                       │  + training_config.json
                                       ▼
┌──────────────────────────────────────────────────────────────────┐
│  Local machine (offline, CPU)                                     │
│                                                                     │
│  ┌────────────┐  upload   ┌───────────────────────────────────┐  │
│  │  React      │ ────────▶ │  FastAPI backend                   │  │
│  │  dashboard  │ ◀──────── │  backend/api/routes.py             │  │
│  │  (Vite dev  │  JSON +   │                                     │  │
│  │  server)    │  images   │  ┌───────────────────────────────┐ │  │
│  └────────────┘           │  │ backend/inference/pipeline.py  │ │  │
│                            │  │  1. model_loader.py (ONNX)     │ │  │
│                            │  │  2. postprocessing.py          │ │  │
│                            │  │  3. measurements.py            │ │  │
│                            │  │  4. classification.py          │ │  │
│                            │  └───────────────────────────────┘ │  │
│                            │  → backend/schemas/AnalysisResult   │  │
│                            │  → backend/reports/ (CSV/XLSX/PDF)  │  │
│                            └───────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

## Module responsibilities

### `backend/inference/model_loader.py`
Loads the ONNX model + `training_config.json`, and reproduces the *exact*
preprocessing/normalization pipeline the model was trained with (read from
config, not re-guessed). `CrackSegmentationModel.predict()` takes a raw BGR
image at any resolution and returns a probability map + binary mask at the
*original* resolution (the model's own 384×384 working resolution is an
internal detail — predictions are upsampled with bilinear interpolation on
the probability map, then thresholded, which preserves boundary quality far
better than resizing an already-binary mask).

### `backend/measurement/postprocessing.py`
Deterministic image processing on the raw mask: morphological gap-closing,
small-object removal, hole-filling, skeletonization, and Euclidean distance
transform (the basis for width estimation). No model/AI involved past this
point — same code path regardless of which architecture produced the mask.

### `backend/measurement/measurements.py`
Turns a cleaned mask into real numbers: per-crack length (chain-code
skeleton-length estimation), average/max width (`2 × distance_transform` at
skeleton points — a genuine per-point subpixel estimate, not one number for
the whole blob), crack count, coverage %, branch count (skeleton topology
analysis), orientation (principal-axis / PCA per crack). See
`tests/unit/test_measurements.py` for verification against synthetic shapes
of known geometry.

**Implementation note worth knowing**: connected-component bounding boxes
are padded with real background margin before distance-transform/skeleton
computation — cropping exactly to a component's bounding box leaves *zero*
background pixels inside the crop whenever a component fills its own bbox
(true of any solid blob), which breaks distance-transform (no background to
measure distance to). This was a real bug caught during development (see
git history / development notes) — worth knowing if extending this code.

### `backend/measurement/classification.py`
microcrack/hairline/fine/macro classification from
`config/classification_thresholds.yaml` — millimetre bands when calibrated,
a separate documented pixel-based fallback when not (never silently invents
a physical measurement from an uncalibrated image).

### `backend/inference/pipeline.py`
Orchestrates the above into one call: `CrackAnalysisPipeline.analyze()`
returns an `AnalysisResult` (the canonical schema, `backend/schemas/analysis_result.py`)
plus the raw mask/probability map the API needs for rendering overlays.
`build_result()` is exposed separately so the API's calibration-update
endpoint can recompute measurements from an already-computed mask without
re-running inference.

### `backend/api/`
- `routes.py` — the REST API (upload/analyze, fetch result, fetch image
  variants, recalibrate, download reports, system info).
- `store.py` — in-memory analysis store (this is a local single-user desktop
  tool; no database).
- `visualization.py` — renders the six image views (original/enhanced/mask/
  overlay/heatmap/skeleton) from a stored analysis's raw arrays.

### `backend/reports/`
CSV, Excel, PDF, and PNG export — all driven by the same `AnalysisResult`
schema, so what the dashboard shows and what a downloaded report contains
can never drift apart.

### `frontend/`
React + TypeScript dashboard — see `docs/user_guide.md`.

## Data flow for one analysis

1. User uploads an image via the dashboard → `POST /api/analyze`.
2. `model_loader.py` preprocesses (per `training_config.json`) and runs ONNX
   inference → probability map + binary mask.
3. `postprocessing.py` cleans the mask.
4. `measurements.py` computes real geometry per connected component.
5. `classification.py` labels each crack.
6. `pipeline.py` assembles everything into an `AnalysisResult` and the API
   stores it (`store.py`) keyed by a UUID, returned to the frontend.
7. The frontend fetches image variants and renders statistics/charts/table
   from the returned JSON; report downloads hit `/report/{format}` on demand.

## Why an in-memory store, not a database

This is a single-user, offline desktop tool. A database would add a real
dependency (and a plausible source of "it's not actually offline" doubt) for
no benefit a Python dict doesn't already provide at this scale. Restarting
the backend clears history — an explicit, documented tradeoff, not an
oversight (re-analysis is fast: see the CPU inference timing test in
`tests/integration/test_inference_pipeline.py`).
