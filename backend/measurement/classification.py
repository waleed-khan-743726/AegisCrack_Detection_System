"""Classifies detected cracks into microcrack/hairline/fine/macro bands,
loaded from config/classification_thresholds.yaml (not hardcoded), so the
bands can be retuned to a different inspection standard without touching code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "classification_thresholds.yaml"


@dataclass(frozen=True)
class ClassBand:
    name: str
    min_value: float
    max_value: float | None  # None = unbounded above


class CrackClassifier:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        with open(config_path) as f:
            config = yaml.safe_load(f)

        self.mm_bands = [
            ClassBand(c["name"], c["min_width_mm"], c["max_width_mm"]) for c in config["classes"]
        ]
        self.px_bands = [
            ClassBand(c["name"], c["min_width_px"], c["max_width_px"])
            for c in config["uncalibrated_pixel_thresholds"]["classes"]
        ]
        self._validate_bands(self.mm_bands, "classes (mm)")
        self._validate_bands(self.px_bands, "uncalibrated_pixel_thresholds.classes (px)")

    @staticmethod
    def _validate_bands(bands: list[ClassBand], label: str) -> None:
        sorted_bands = sorted(bands, key=lambda b: b.min_value)
        for prev, curr in zip(sorted_bands, sorted_bands[1:]):
            if prev.max_value is None or prev.max_value != curr.min_value:
                raise ValueError(
                    f"{label}: bands must be contiguous with no gaps/overlaps "
                    f"(band {prev.name!r} ends at {prev.max_value}, "
                    f"band {curr.name!r} starts at {curr.min_value})"
                )

    @staticmethod
    def _classify(value: float, bands: list[ClassBand]) -> str:
        for band in bands:
            if band.max_value is None:
                if value >= band.min_value:
                    return band.name
            elif band.min_value <= value < band.max_value:
                return band.name
        # value is below every band's min (e.g. negative, shouldn't happen for
        # a real width) — fall back to the narrowest band rather than raising,
        # since this is a display classification, not a hard validation gate.
        return min(bands, key=lambda b: b.min_value).name

    def classify(self, average_width_px: float, px_per_mm: float | None) -> str:
        if px_per_mm is not None and px_per_mm > 0:
            width_mm = average_width_px / px_per_mm
            return self._classify(width_mm, self.mm_bands)
        return self._classify(average_width_px, self.px_bands)
