"""CSV export of a completed analysis: a metric/value summary block followed
by a blank-line-separated table with one row per detected crack."""
from __future__ import annotations

import csv
from pathlib import Path

from backend.reports._common import CRACK_FIELD_NAMES, classification_rows, crack_row, summary_rows
from backend.schemas.analysis_result import AnalysisResult


def generate_csv(result: AnalysisResult, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(["metric", "value"])
        for metric, value in summary_rows(result):
            writer.writerow([metric, value])
        for classification, count in classification_rows(result):
            writer.writerow([f"classification_{classification}", count])

        writer.writerow([])
        writer.writerow(CRACK_FIELD_NAMES)
        for crack in result.cracks:
            writer.writerow(crack_row(crack))

    return output_path
