# Installation Guide

## Requirements

- Windows 10/11 (this guide; the Python/Node stack is cross-platform but
  paths below assume Windows)
- Python 3.10+ (developed and verified against 3.14.3 — PyTorch 2.12+ and
  the rest of this stack support it; if you're on an older Python, 3.10-3.13
  also work with the same `requirements.txt`)
- Node.js 18+ (developed against 24.14.1)
- ~5GB free disk space (datasets + model + dependencies)
- No GPU required for the local application (inference runs on CPU via ONNX
  Runtime). A GPU is only used for training, on Google Colab — see
  `docs/training_guide.md`.

## 1. Python environment

From the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Verify:

```powershell
python -c "import torch, segmentation_models_pytorch, onnxruntime, cv2, fastapi; print('OK')"
```

## 2. Frontend environment

```powershell
cd frontend
npm install
cd ..
```

## 3. The trained model

Model weights are not committed to this repository (they're large binary
files — see `.gitignore`). You need three files in place before the backend
can run real analyses:

| File | Location |
|---|---|
| `model.onnx` | `models/onnx/crack_segmentation.onnx` (can be renamed) |
| `model.onnx.data` | `models/onnx/model.onnx.data` (**must keep this exact filename** — it's referenced internally by the `.onnx` file) |
| `training_config.json` | `config/training_config.json` |

These come from running the Colab training notebook — see
`docs/training_guide.md` for the full walkthrough. Without these files, the
backend starts fine but `/api/analyze` returns a clear `503` error rather
than a fake result (this system never simulates model output).

## 4. Running the application

Two processes, two terminals, from the project root:

**Backend:**
```powershell
.venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload --port 8000
```

**Frontend:**
```powershell
cd frontend
npm run dev
```

Open the URL Vite prints (typically `http://localhost:5173`). The frontend
dev server proxies `/api/*` to the backend automatically (configured in
`frontend/vite.config.ts`) — no manual URL configuration needed.

## 5. Verifying the install

```powershell
python -m pytest tests/ -q
```

Should report all tests passing (some integration tests are automatically
skipped — not failed — until the trained model is in place per step 3).

## 6. Confirming offline operation

Once running, disconnect from the network (or use your OS firewall to block
the backend process) and confirm image upload, analysis, and report
downloads all still work. This project makes no external network calls at
runtime — everything after setup runs from local files and local compute.
