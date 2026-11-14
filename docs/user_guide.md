# User Guide

## Starting the application

See `docs/installation_guide.md`. In short: run the backend
(`uvicorn backend.main:app --reload --port 8000`) and the frontend
(`npm run dev` inside `frontend/`), then open the dashboard URL Vite prints.

## Analyzing an image

1. **Upload** — use the upload panel to select or drag in a concrete surface
   photo. If you know the scale (e.g. a reference object of known width in
   the frame, or a known camera/sensor field of view), enter a calibration
   value in **pixels per millimetre** before analyzing — this is what lets
   the system report real millimetre measurements instead of pixel-only
   ones. You can skip this and calibrate afterward (see below).
2. **Analyze** — the model runs locally on CPU; typical inference is well
   under a second per image (a real GPU/model is not required for using the
   app day-to-day, only for the one-time training step).
3. If the header shows **"Model unavailable"**, the backend couldn't find a
   trained model at `models/onnx/` — see `docs/installation_guide.md` step 3.
   Analysis is disabled until this is resolved; the app does not fall back
   to a fake result.

## Reading the results

- **Image views** — switch between Original, Enhanced (the same
  preprocessing the model was trained with, e.g. illumination correction +
  CLAHE), Segmentation Mask, Overlay, Heatmap (raw model confidence, not
  thresholded), and Skeleton (the medial-axis line used for length/width
  measurement — useful for sanity-checking *why* a measurement came out the
  way it did).
- **Statistics panel** — crack count, total length, average/max width,
  coverage percentage, branch count, crack density, orientation, model
  confidence, and inference time. Millimetre values only appear once a
  calibration is set; otherwise only pixel values are shown (the app never
  guesses a scale for you).
- **Calibration control** — set or change the px/mm value after the fact.
  This recomputes measurements from the already-detected mask instantly —
  it does not re-run the model, so it's effectively free.
- **Charts** — classification breakdown (microcrack/hairline/fine/macro) and
  a length/width distribution across the individual detected cracks.
- **Detected crack table** — one row per crack: length, width, orientation,
  and classification.
- **Downloads** — CSV, Excel, and PDF reports, plus a high-resolution PNG of
  the overlay, generated from exactly the data shown on screen.
- **History** — previous analyses from this session are listed and can be
  reopened without re-uploading (cleared on backend restart — see
  `docs/architecture.md` for why).
- **System information** (footer) — confirms offline operation, shows the
  loaded model's configuration, and basic platform info. Worth checking if
  something seems off (e.g. "Model unavailable").

## Classification thresholds

Microcrack / hairline / fine / macro bands are defined in
`config/classification_thresholds.yaml` (millimetre-based) and a documented
pixel-based fallback for uncalibrated images. Edit that file to match a
different inspection standard — no code changes needed; see the comments in
the file itself.

## Interpreting confidence and metrics

The model's real, measured performance (not a marketing number) is in
`docs/model_architecture.md` and `config/training_config.json`: roughly
Dice 0.79 / IoU 0.65 on held-out test images, and Dice 0.81 / IoU 0.69
specifically on fine/hairline cracks. Treat per-image "confidence" as a
useful signal, not a guarantee — like any ML system, it can be wrong,
especially on surface textures or lighting conditions very different from
the training data (concrete/masonry surfaces, photographed at close range).
