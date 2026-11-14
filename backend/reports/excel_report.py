"""Excel export of a completed analysis: a "Summary" sheet (aggregate stats,
calibration, image info, timestamp) and a "Detected Cracks" sheet (one row
per crack), with light formatting so it reads as inspection output."""
from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from backend.reports._common import CRACK_FIELD_NAMES, classification_rows, crack_row, summary_rows
from backend.schemas.analysis_result import AnalysisResult

_HEADER_FONT = Font(bold=True)


def _style_header_row(ws: Worksheet, row: int = 1) -> None:
    for cell in ws[row]:
        cell.font = _HEADER_FONT


def _autosize_columns(ws: Worksheet, ncols: int) -> None:
    for col_idx in range(1, ncols + 1):
        letter = get_column_letter(col_idx)
        max_len = max((len(str(cell.value)) for cell in ws[letter] if cell.value is not None), default=8)
        ws.column_dimensions[letter].width = min(max(max_len + 2, 10), 40)


def generate_excel(result: AnalysisResult, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()

    summary_ws = wb.active
    summary_ws.title = "Summary"
    summary_ws.append(["Metric", "Value"])
    _style_header_row(summary_ws)
    summary_ws.freeze_panes = "A2"
    for metric, value in summary_rows(result):
        summary_ws.append([metric, value])
    summary_ws.append([])
    breakdown_row = summary_ws.max_row + 1
    summary_ws.append(["Classification breakdown"])
    summary_ws.cell(row=breakdown_row, column=1).font = _HEADER_FONT
    for classification, count in classification_rows(result):
        summary_ws.append([classification, count])
    _autosize_columns(summary_ws, 2)

    cracks_ws = wb.create_sheet("Detected Cracks")
    cracks_ws.append([name.replace("_", " ").title() for name in CRACK_FIELD_NAMES])
    _style_header_row(cracks_ws)
    cracks_ws.freeze_panes = "A2"
    for crack in result.cracks:
        cracks_ws.append(crack_row(crack))
    _autosize_columns(cracks_ws, len(CRACK_FIELD_NAMES))

    wb.save(str(output_path))
    return output_path
