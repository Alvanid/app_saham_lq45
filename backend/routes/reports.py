from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["reports"])


@router.get("/reports/csv")
def export_csv() -> dict:
    return {
        "ok": False,
        "message": "csv_export_not_implemented_yet",
    }


@router.get("/reports/pdf")
def export_pdf() -> dict:
    return {
        "ok": False,
        "message": "pdf_export_not_implemented_yet",
    }

