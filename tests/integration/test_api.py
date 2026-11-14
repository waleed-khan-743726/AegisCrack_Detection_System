"""End-to-end API tests, real model + real image through the actual HTTP
routes (FastAPI TestClient, in-process — no network, still exercises the
real request/response cycle including multipart upload and file downloads).
"""
import csv
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.inference.model_loader import DEFAULT_CONFIG_PATH, DEFAULT_MODEL_PATH
from backend.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "datasets" / "manifests" / "manifest.csv"

pytestmark = pytest.mark.skipif(
    not (DEFAULT_MODEL_PATH.exists() and DEFAULT_CONFIG_PATH.exists()),
    reason="trained model not present yet — see docs/training_guide.md",
)


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def sample_image_bytes():
    try:
        with open(MANIFEST_PATH, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == "hairline_val"]
        import random

        row = random.Random(3).choice(rows)
        target = PROJECT_ROOT / row["image_path"]
        if target.exists():
            return target.read_bytes()
    except Exception:
        pass
    sample_path = PROJECT_ROOT / "reports" / "samples" / "sample_deliverable" / "01_original.png"
    return sample_path.read_bytes()


def test_health_check(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_system_info_reports_offline(client):
    resp = client.get("/api/system-info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["offline"] is True


def test_analyze_rejects_empty_upload(client):
    resp = client.post("/api/analyze", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert resp.status_code == 400


def test_analyze_rejects_non_image(client):
    resp = client.post("/api/analyze", files={"file": ("not_an_image.txt", b"hello world", "text/plain")})
    assert resp.status_code == 400


def test_analyze_real_image_end_to_end(client, sample_image_bytes):
    resp = client.post(
        "/api/analyze",
        files={"file": ("crack.jpg", sample_image_bytes, "image/jpeg")},
        data={"px_per_mm": "10.0"},
    )
    assert resp.status_code == 200, resp.text
    result = resp.json()
    assert "cracks" in result
    assert result["calibration"]["px_per_mm"] == 10.0
    assert result["crack_count"] == len(result["cracks"])
    assert result["image_filename"]  # routes.py sets this to the analysis id


@pytest.fixture(scope="module")
def analysis_id(client, sample_image_bytes):
    resp = client.post("/api/analyze", files={"file": ("crack.jpg", sample_image_bytes, "image/jpeg")}, data={"px_per_mm": "10.0"})
    return resp.json()["image_filename"]


def test_get_analysis_by_id(client, analysis_id):
    resp = client.get(f"/api/analyses/{analysis_id}")
    assert resp.status_code == 200
    assert resp.json()["image_filename"] == analysis_id


def test_get_analysis_unknown_id_404s(client):
    resp = client.get("/api/analyses/does-not-exist")
    assert resp.status_code == 404


@pytest.mark.parametrize("variant", ["original", "enhanced", "mask", "overlay", "heatmap", "skeleton"])
def test_get_all_image_variants(client, analysis_id, variant):
    resp = client.get(f"/api/analyses/{analysis_id}/image/{variant}")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert len(resp.content) > 100  # a real PNG, not an empty/error stub
    assert resp.content[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("report_format,magic", [("csv", None), ("excel", b"PK"), ("pdf", b"%PDF"), ("png", b"\x89PNG")])
def test_download_all_report_formats(client, analysis_id, report_format, magic):
    resp = client.get(f"/api/analyses/{analysis_id}/report/{report_format}")
    assert resp.status_code == 200
    assert len(resp.content) > 50
    if magic is not None:
        assert resp.content[: len(magic)] == magic
    assert "attachment" in resp.headers.get("content-disposition", "")


def test_recalibrate_updates_mm_measurements_without_rerunning_inference(client, analysis_id):
    before = client.get(f"/api/analyses/{analysis_id}").json()

    resp = client.patch(f"/api/analyses/{analysis_id}/calibration", data={"px_per_mm": "20.0"})
    assert resp.status_code == 200
    after = resp.json()

    assert after["calibration"]["px_per_mm"] == 20.0
    # inference timing/confidence must be carried over unchanged, not
    # recomputed — recalibration shouldn't imply re-running the model
    assert after["inference_time_ms"] == before["inference_time_ms"]
    assert after["model_confidence"] == before["model_confidence"]
    if after["crack_count"] > 0:
        # doubling px_per_mm should halve the reported mm length
        assert abs(after["total_length_mm"] - before["total_length_mm"] / 2) < 1e-6


def test_recalibrate_unknown_id_404s(client):
    resp = client.patch("/api/analyses/does-not-exist/calibration", data={"px_per_mm": "10"})
    assert resp.status_code == 404


def test_list_analyses_includes_recent(client, analysis_id):
    resp = client.get("/api/analyses")
    assert resp.status_code == 200
    ids = [a["image_filename"] for a in resp.json()]
    assert analysis_id in ids
