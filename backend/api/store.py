"""In-memory analysis store.

This is a local, single-user, offline desktop tool — no database, no
multi-user concerns. Each analysis lives in process memory for the lifetime
of the backend, keyed by a UUID handed back to the frontend. Restarting the
server clears history, which is an acceptable, documented tradeoff for what
this is (re-upload and re-analyze is instant on CPU anyway — see the
inference timing test in tests/integration/).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np

from backend.schemas.analysis_result import AnalysisResult


@dataclass
class StoredAnalysis:
    id: str
    result: AnalysisResult
    original_image: np.ndarray  # BGR
    probability_map: np.ndarray  # float32 HxW, original resolution
    cleaned_mask: np.ndarray  # uint8 {0,1} HxW, original resolution
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class AnalysisStore:
    def __init__(self, max_entries: int = 50) -> None:
        self._entries: dict[str, StoredAnalysis] = {}
        self._order: list[str] = []
        self.max_entries = max_entries

    def add(self, result: AnalysisResult, original_image: np.ndarray, probability_map: np.ndarray, cleaned_mask: np.ndarray) -> StoredAnalysis:
        analysis_id = str(uuid.uuid4())
        entry = StoredAnalysis(
            id=analysis_id,
            result=result,
            original_image=original_image,
            probability_map=probability_map,
            cleaned_mask=cleaned_mask,
        )
        self._entries[analysis_id] = entry
        self._order.append(analysis_id)
        if len(self._order) > self.max_entries:
            oldest = self._order.pop(0)
            del self._entries[oldest]
        return entry

    def get(self, analysis_id: str) -> StoredAnalysis | None:
        return self._entries.get(analysis_id)

    def update_result(self, analysis_id: str, result: AnalysisResult) -> None:
        if analysis_id in self._entries:
            self._entries[analysis_id].result = result

    def list_recent(self) -> list[StoredAnalysis]:
        return [self._entries[i] for i in reversed(self._order)]


# module-level singleton — fine for a single-process local desktop server
store = AnalysisStore()
