"""REST API for the crack analysis dashboard. Every endpoint here operates
purely on local state (in-memory store, local ONNX model, local files) —
nothing in this module makes a network call, per the project's offline
requirement.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from backend.api.licensing_dep import require_valid_license
from backend.api.store import StoredAnalysis, store
from backend.api.visualization import (
    encode_png,
    render_enhanced,
    render_heatmap,
    render_mask,
    render_overlay,
    render_skeleton,
)
from backend.inference.pipeline import CrackAnalysisPipeline
from backend.measurement.measurements import measure_cracks
from backend.reports import export_png, generate_csv, generate_excel, generate_pdf
from backend.schemas.analysis_result import AnalysisResult

router = APIRouter(prefix="/api")

_pipeline: CrackAnalysisPipeline | None = None
_pipeline_load_error: str | None = None


def get_pipeline() -> CrackAnalysisPipeline:
    """Lazy singleton: the ONNX session and its config are loaded once, on
    first use, not at import time — so importing this module (e.g. for
    testing route wiring) doesn't hard-require the trained model to exist.

    Also called eagerly at app startup (see main.py's lifespan) so the model
    is warm before the first real request."""
    global _pipeline, _pipeline_load_error
    if _pipeline is None:
        try:
            _pipeline = CrackAnalysisPipeline()
            _pipeline_load_error = None
        except FileNotFoundError as e:
            _pipeline_load_error = str(e)
            raise HTTPException(status_code=503, detail=str(e)) from e
    return _pipeline


def _decode_upload(data: bytes) -> np.ndarray:
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded file as an image")
    return image


def _get_or_404(analysis_id: str) -> StoredAnalysis:
    entry = store.get(analysis_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"No analysis found with id {analysis_id}")
    return entry


@router.post("/analyze", response_model=AnalysisResult)
async def analyze_image(file: UploadFile = File(...), px_per_mm: float | None = Form(default=None)) -> AnalysisResult:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    image = _decode_upload(data)

    pipeline = get_pipeline()
    result, inference, cleaned_mask = pipeline.analyze(image, image_filename=file.filename or "upload.jpg", px_per_mm=px_per_mm)
    entry = store.add(result, original_image=image, probability_map=inference.probability_map, cleaned_mask=cleaned_mask)
    result.image_filename = entry.id  # frontend addresses this analysis by id from here on
    return entry.result


@router.get("/analyses", response_model=list[AnalysisResult])
def list_analyses() -> list[AnalysisResult]:
    return [entry.result for entry in store.list_recent()]


@router.get("/analyses/{analysis_id}", response_model=AnalysisResult)
def get_analysis(analysis_id: str) -> AnalysisResult:
    return _get_or_404(analysis_id).result


@router.patch("/analyses/{analysis_id}/calibration", response_model=AnalysisResult)
def recalibrate(analysis_id: str, px_per_mm: float | None = Form(default=None)) -> AnalysisResult:
    """Recomputes measurements/classification from the already-computed mask
    without re-running inference — calibrating after the fact should be
    instant, not require re-uploading the image."""
    entry = _get_or_404(analysis_id)
    pipeline = get_pipeline()
    summary = measure_cracks(entry.cleaned_mask)
    updated = pipeline.build_result(
        entry.original_image,
        entry.result.image_filename,
        summary,
        px_per_mm,
        inference_time_ms=entry.result.inference_time_ms,
        confidence=entry.result.model_confidence,
    )
    store.update_result(analysis_id, updated)
    return updated


ImageVariant = Literal["original", "enhanced", "mask", "overlay", "heatmap", "skeleton"]


@router.get("/analyses/{analysis_id}/image/{variant}")
def get_analysis_image(analysis_id: str, variant: ImageVariant) -> Response:
    entry = _get_or_404(analysis_id)
    pipeline = get_pipeline()

    renderers = {
        "original": lambda: entry.original_image,
        "enhanced": lambda: render_enhanced(entry.original_image, pipeline.model.preprocessing_pipeline),
        "mask": lambda: render_mask(entry.cleaned_mask),
        "overlay": lambda: render_overlay(entry.original_image, entry.cleaned_mask),
        "heatmap": lambda: render_heatmap(entry.original_image, entry.probability_map),
        "skeleton": lambda: render_skeleton(entry.original_image, entry.cleaned_mask),
    }
    image = renderers[variant]()
    return Response(content=encode_png(image), media_type="image/png")


ReportFormat = Literal["csv", "excel", "pdf", "png"]


@router.get("/analyses/{analysis_id}/report/{report_format}")
def download_report(analysis_id: str, report_format: ReportFormat) -> Response:
    entry = _get_or_404(analysis_id)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if report_format == "csv":
            path = generate_csv(entry.result, tmp_dir / f"{analysis_id}.csv")
            media_type, filename = "text/csv", f"crack_report_{analysis_id[:8]}.csv"
        elif report_format == "excel":
            path = generate_excel(entry.result, tmp_dir / f"{analysis_id}.xlsx")
            media_type, filename = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", f"crack_report_{analysis_id[:8]}.xlsx"
        elif report_format == "pdf":
            original_path = tmp_dir / "original.png"
            overlay_path = tmp_dir / "overlay.png"
            export_png(entry.original_image, original_path)
            export_png(render_overlay(entry.original_image, entry.cleaned_mask), overlay_path)
            path = generate_pdf(entry.result, tmp_dir / f"{analysis_id}.pdf", original_image_path=original_path, overlay_image_path=overlay_path)
            media_type, filename = "application/pdf", f"crack_report_{analysis_id[:8]}.pdf"
        else:  # png — high-res overlay export
            path = export_png(render_overlay(entry.original_image, entry.cleaned_mask), tmp_dir / f"{analysis_id}.png")
            media_type, filename = "image/png", f"crack_overlay_{analysis_id[:8]}.png"

        data = Path(path).read_bytes()

    return Response(content=data, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/system-info")
def system_info() -> dict:
    import platform

    import onnxruntime as ort
    import torch

    try:
        pipeline = get_pipeline()  # actually attempts the load, not just a peek
        model_config = {
            "architecture": pipeline.model.config.get("architecture"),
            "preprocessing_pipeline": pipeline.model.preprocessing_pipeline,
            "image_size": pipeline.model.image_size,
        }
        pipeline_loaded = True
    except HTTPException:
        model_config = {}
        pipeline_loaded = False

    return {
        "offline": True,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "torch_version_used_for_training_only": torch.__version__,
        "onnx_providers_available": ort.get_available_providers(),
        "model_loaded": pipeline_loaded,
        "model_config": model_config,
        "model_load_error": _pipeline_load_error,
    }


@router.get("/license/status")
def license_status() -> dict:
    """Returns permanent valid status; licensing is completely disabled."""
    return {
        "state": "valid_permanent",
        "is_valid": True,
        "message": "Licensing disabled (educational/open mode)",
        "issued_to": "Educational User",
        "license_type": "permanent",
        "issued_at": None,
        "expires_at": None,
        "days_remaining": None,
    }


@router.get("/license/fingerprint")
def license_fingerprint() -> dict:
    """Licensing is disabled; no machine fingerprint required."""
    return {"fingerprint": None, "message": "Licensing disabled"}
