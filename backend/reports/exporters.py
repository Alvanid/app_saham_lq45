from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fpdf import FPDF
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas


@dataclass(frozen=True)
class ReportPaths:
    export_dir: str = "exported_reports"


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def export_csv_bytes(rows: List[Dict[str, Any]]) -> bytes:
    df = pd.DataFrame(rows)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def export_pdf_bytes(
    *,
    logo_path: Optional[str],
    title: str,
    rows: List[Dict[str, Any]],
    chart_png_bytes: Optional[bytes],
    print_date: Optional[str] = None,
) -> bytes:
    """Create a simple PDF report.

    Uses reportlab for portability.
    """
    print_date = print_date or datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4

    y = height - 1.5 * cm

    # Logo (optional)
    if logo_path and os.path.exists(logo_path):
        try:
            c.drawImage(logo_path, 1.0 * cm, height - 3.0 * cm, width=2.0 * cm, height=2.0 * cm, preserveAspectRatio=True)
        except Exception:
            pass

    c.setFont("Helvetica-Bold", 16)
    c.drawString(4.0 * cm, y, title)

    c.setFont("Helvetica", 10)
    c.drawString(4.0 * cm, y - 0.6 * cm, f"Tanggal cetak laporan: {print_date}")

    y = y - 1.2 * cm

    # Table header
    c.setFont("Helvetica-Bold", 9)
    headers = list(rows[0].keys()) if rows else [
        "tanggal",
        "kode saham",
        "harga open",
        "harga high",
        "harga low",
        "harga close",
        "volume",
        "hasil prediksi",
        "selisih prediksi",
        "status naik/turun",
    ]

    col_x = [1.0 * cm + i * 1.9 * cm for i in range(min(5, len(headers)))]

    # Render a small subset of columns as rows for legibility
    # (full table will be implemented later)
    use_cols = headers[:5] if headers else headers

    for x, h in zip(col_x[: len(use_cols)], use_cols):
        c.drawString(x, y, str(h)[:18])

    y -= 0.4 * cm
    c.setFont("Helvetica", 8)

    for row in rows[:30]:
        for i, h in enumerate(use_cols):
            x = col_x[i]
            val = row.get(h, "")
            c.drawString(x, y, str(val)[:18])
        y -= 0.35 * cm
        if y < 1.5 * cm:
            c.showPage()
            y = height - 1.5 * cm
            c.setFont("Helvetica", 8)

    # Chart (optional)
    if chart_png_bytes:
        try:
            img_buf = io.BytesIO(chart_png_bytes)
            c.drawImage(img_buf, 1.0 * cm, 1.0 * cm, width=17 * cm, height=8 * cm, preserveAspectRatio=True, mask='auto')
        except Exception:
            pass

    c.showPage()
    c.save()

    buf.seek(0)
    return buf.read()

