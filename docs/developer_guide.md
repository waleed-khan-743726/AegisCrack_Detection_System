# Developer Guide

## Adding a new preprocessing technique

1. Add the function to `utils/preprocessing.py` (operates on a uint8 BGR
   image, returns the same shape/dtype).
2. Add it to the `PIPELINES` dict there (as a step in a named pipeline, or a
   new pipeline).
3. Copy the same function into the corresponding cell of
   `training/scripts/generate_colab_notebook.py` (the notebook is
   self-contained by design — see that file's module docstring — so it
   can't `import` from `utils/`), then run
   `python training/scripts/generate_colab_notebook.py` to regenerate
   `training/notebooks/colab_training.ipynb`.
4. Add a test in `tests/unit/test_preprocessing.py` (shape/dtype at minimum;
   a "did it actually change something" check for anything non-trivial —
   see `test_clahe_increases_local_contrast_on_flat_image` for the pattern).
5. Re-run the Colab notebook's preprocessing ablation stage to see if it
   actually helps before assuming it does.

## Adding a new augmentation

Same pattern as above, in `utils/augmentation.py` /
`training/scripts/generate_colab_notebook.py`'s augmentation cell / `POLICIES`.

## Adding a new architecture or loss to the training bake-off

Edit `ARCHITECTURES` / `LOSSES` in
`training/scripts/generate_colab_notebook.py`, regenerate the notebook, and
re-run Stage 1/2. `backend/inference/model_loader.py` doesn't need to change
for a new *encoder* (it reads architecture details from
`training_config.json`), but a genuinely new architecture class not covered
by `segmentation_models_pytorch`'s common interface may need loader changes.

## Adding a new measurement

`backend/measurement/measurements.py`'s `MeasurementSummary` /
`CrackMeasurement` dataclasses are the extension points. Add the field,
compute it in `measure_cracks()` / `_measure_single_component()`, then:
1. Add a corresponding field to `backend/schemas/analysis_result.py`
   (`AnalysisResult` and/or `DetectedCrack`).
2. Wire it through `backend/inference/pipeline.py`'s `_build_result()`.
3. **Write a test against synthetic geometry of known ground truth** in
   `tests/unit/test_measurements.py` before trusting the number — this is
   the pattern every existing measurement follows (see e.g.
   `test_measure_cracks_single_bar_length_and_width`). A visually-plausible
   number is not the same as a correct one; the padded-bbox distance-transform
   bug caught during development (see `docs/architecture.md`) produced
   visually-plausible-looking code that was wrong by 20x until a
   known-geometry test caught it.
4. If it should appear in reports, add it to `backend/reports/_common.py`'s
   `summary_rows()` / `crack_row()` (shared by all three tabular formats).

## Adding a new report format

Follow the pattern in `backend/reports/`: a `generate_x(result, output_path, ...) -> Path`
function, using `_common.py`'s shared field layout, re-exported from
`backend/reports/__init__.py`, wired into `backend/api/routes.py`'s
`download_report` endpoint, tested in `tests/unit/test_reports.py` with a
real content check (not just "file exists").

## Adding a new API endpoint

`backend/api/routes.py`. Keep the in-memory `store.py` as the only state —
don't introduce a database for something this in-memory-appropriate (see
`docs/architecture.md` for the reasoning) unless requirements genuinely
change (e.g. multi-user, persistence across restarts becomes a real need).

## Running tests

```bash
python -m pytest tests/ -q                    # everything
python -m pytest tests/unit/ -q                # fast, no model required
python -m pytest tests/integration/ -q         # needs the trained model in place
python -m pytest tests/unit/test_measurements.py -v   # one file, verbose
```

Integration tests are automatically skipped (not failed) when the model
isn't present, so `tests/unit/` alone is a fast pre-commit check.

## Regenerating the training notebook

Never hand-edit `training/notebooks/colab_training.ipynb` — edit
`training/scripts/generate_colab_notebook.py` and run it. Then run
`python -m pytest tests/unit/test_notebook.py -q` to validate the result
(valid JSON, every code cell syntactically valid Python, and a tripwire
check that key pipeline stages weren't accidentally dropped).

## Code style

- No comments explaining *what* code does (names should do that) — only
  *why*, when genuinely non-obvious (a hidden constraint, a workaround, a
  surprising bug source).
- Type hints throughout (Python) / TypeScript types throughout (frontend).
- No placeholder/TODO code, no simulated model output, no fabricated
  measurements — see the project's own no-simulation requirement, which
  applies to every module including tests (test fixtures are fixtures, never
  presented as real results).
