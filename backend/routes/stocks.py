from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["stocks"])


# NOTE: This is a placeholder route. The full implementation (Yahoo Finance fetch + LQ45 universe)
# will be added in subsequent steps.
LQ45_SYMBOLS = [
    "ADRO.JK",
    "AMMN.JK",
    "ANTM.JK",
    "ASII.JK",
    "BBCA.JK",
    "BBNI.JK",
    "BBRI.JK",
    "BBTN.JK",
    "BMRI.JK",
    "BRIS.JK",
    "BRPT.JK",
    "BUKA.JK",
    "CPIN.JK",
    "EMTK.JK",
    "ESSA.JK",
    "EXCL.JK",
    "GOTO.JK",
    "HRUM.JK",
    "ICBP.JK",
    "INCO.JK",
    "INDF.JK",
    "INKP.JK",
    "KLBF.JK",
    "MAPA.JK",
    "MDKA.JK",
    "MEDC.JK",
    "PGAS.JK",
    "PTBA.JK",
    "SMGR.JK",
    "TLKM.JK",
    "TOWR.JK",
    "UNTR.JK",
    "UNVR.JK",
    "WIFI.JK",
    "AKRA.JK",
    "ACES.JK",
    "GGRM.JK",
    "HMSP.JK",
    "JPFA.JK",
    "MAPI.JK",
    "MBMA.JK",
    "NCKL.JK",
    "SCMA.JK",
    "SIDO.JK",
    "TKIM.JK",
]


@router.get("/stocks")
def get_stocks() -> dict:
    return {
        "ok": True,
        "universe": "LQ45",
        "count": len(LQ45_SYMBOLS),
        "symbols": LQ45_SYMBOLS,
    }


@router.get("/stock/{symbol}")
def get_stock(symbol: str) -> dict:
    symbol = symbol.strip().upper()
    if symbol not in LQ45_SYMBOLS:
        # Keep response stable; client will use ok/message.
        return {
            "ok": False,
            "message": "unknown_symbol",
            "symbol": symbol,
        }
    return {
        "ok": True,
        "symbol": symbol,
        "universe": "LQ45",
    }

