"""FastAPI entrypoint for the Concrete Crack Detection & Analysis System.

Run locally with: uvicorn backend.main:app --reload
Fully offline — no external network calls are made by this service.
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router as api_router
from backend.api.routes import get_pipeline

FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the ONNX model once at startup, not on the first request — makes
    # load failures show up immediately in the server log.
    try:
        get_pipeline()
        logger.info("Crack segmentation model loaded successfully.")
    except HTTPException as e:
        logger.warning("Crack segmentation model NOT loaded at startup: %s", e.detail)
    yield


app = FastAPI(
    title="Concrete Crack Detection & Analysis System",
    version="0.1.0",
    description="Offline crack detection, measurement, and reporting API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


# Serves the built React app directly from this same process/port when a
# production build exists (frontend/dist/, produced by `npm run build`) —
# this is what makes a single-process, no-Node-at-runtime deliverable
# possible. Mounted at "/" AFTER every /api/* route above, so those explicit
# routes always take precedence over the static-file catch-all. In local dev
# (no frontend/dist/, using `npm run dev` on :5173 instead) this mount is
# simply skipped.
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
