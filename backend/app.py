from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.services.data_yfinance import YahooConfig, fetch_ohlcv
from backend.services.model_ann import ANNConfig, load_ann
from backend.services.preprocessing import inverse_transform_values
from backend.training.pipeline_train import train_for_symbol

from backend.reports.exporters import export_csv_bytes, export_pdf_bytes


APP_ENV = os.getenv("APP_ENV", "development")
MODEL_DIR = os.getenv("MODEL_DIR", "saved_models")


app = FastAPI(
    title="LQ45 ANN Predictor API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


LQ45_SYMBOLS: List[str] = [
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


class TrainRequest(BaseModel):
    symbols: Optional[List[str]] = None
    window_size: int = 30
    period: str = "5y"


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "app_env": APP_ENV,
        "time": int(time.time()),
    }


@app.get("/stocks")
def get_stocks() -> Dict[str, Any]:
    return {"symbols": LQ45_SYMBOLS}


@app.get("/stock/{symbol}")
def get_stock(symbol: str) -> Dict[str, Any]:
    symbol = symbol.strip().upper()
    if symbol not in LQ45_SYMBOLS:
        raise HTTPException(status_code=400, detail="invalid_symbol")

    df = fetch_ohlcv(symbol=symbol, period="1y", interval="1d", cfg=YahooConfig())
    last = df.iloc[-1]
    return {
        "symbol": symbol,
        "last": {
            "open": float(last["Open"]),
            "high": float(last["High"]),
            "low": float(last["Low"]),
            "close": float(last["Close"]),
            "volume": int(last["Volume"]),
        },
        "history_size": int(len(df)),
    }


@app.post("/train-model")
def post_train_model(req: TrainRequest) -> Dict[str, Any]:
    symbols = req.symbols or LQ45_SYMBOLS[:5]

    results = []
    for sym in symbols:
        model_cfg = ANNConfig(window_size=req.window_size, model_dir=MODEL_DIR)
        res = train_for_symbol(symbol=sym, window_size=req.window_size, model_cfg=model_cfg, period=req.period)
        results.append({
            "symbol": res.symbol,
            "mse": res.mse,
            "rmse": res.rmse,
            "mae": res.mae,
            "accuracy": res.accuracy,
            "model_path": res.model_path,
        })

    return {"count": len(results), "results": results}


@app.get("/predict/{symbol}")
def predict(symbol: str) -> Dict[str, Any]:
    symbol = symbol.strip().upper()
    if symbol not in LQ45_SYMBOLS:
        raise HTTPException(status_code=400, detail="invalid_symbol")

    # Load artifacts
    model_cfg = ANNConfig(model_dir=MODEL_DIR)
    model = load_ann(symbol=symbol, model_dir=MODEL_DIR)

    # Fetch recent close series
    df = fetch_ohlcv(symbol=symbol, period="5y", interval="1d", cfg=YahooConfig())
    close = df["Close"].astype(float).values

    # Load scaler artifact
    scaler_path = os.path.join(MODEL_DIR, f"{symbol}_scaler_minmax.npz")
    if not os.path.exists(scaler_path):
        raise HTTPException(status_code=404, detail="scaler_not_found; run /train-model first")

    scaler_art = np.load(scaler_path)
    # Reconstruct MinMaxScaler inverse transform values
    # sklearn MinMaxScaler stores min_ and scale_.
    # We'll emulate inverse_transform for 1D using preprocessing helper.
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.min_ = scaler_art["min_"]
    scaler.scale_ = scaler_art["scale_"]

    # Prepare latest window
    scaled = scaler.transform(close.reshape(-1, 1)).reshape(-1)
    window = scaled[-model_cfg.window_size :]
    X_window = window.reshape(1, model_cfg.window_size, 1)

    y_pred_scaled = model.predict(X_window, verbose=0).reshape(-1)
    y_pred = inverse_transform_values(y_pred_scaled, scaler=scaler)

    # Also compute last close for delta
    last_close = float(close[-1])
    pred_close = float(y_pred.reshape(-1)[0])

    return {
        "symbol": symbol,
        "last_close": last_close,
        "predicted_close": pred_close,
        "delta": pred_close - last_close,
        "delta_pct": (pred_close - last_close) / (last_close + 1e-12) * 100.0,
    }


# --- Placeholders for remaining endpoints ---

@app.get("/history")
def get_history() -> Dict[str, Any]:
    # Trading/history not implemented yet.
    return {"items": []}


@app.get("/model/metrics")
def model_metrics() -> Dict[str, Any]:
    return {"metrics": []}


@app.get("/chart/{symbol}")
def chart(symbol: str) -> Dict[str, Any]:
    return chart_tf(symbol=symbol, timeframe="1d")


@app.get("/chart/{symbol}/{timeframe}")
def chart_tf(symbol: str, timeframe: str) -> Dict[str, Any]:
    symbol = symbol.strip().upper()
    if symbol not in LQ45_SYMBOLS:
        raise HTTPException(status_code=400, detail="invalid_symbol")

    tf = timeframe.strip().lower()
    if tf not in {"1d", "1m", "1y", "5y"}:
        raise HTTPException(status_code=400, detail="invalid_timeframe")

    from backend.charts.chart_generator import build_chart_response

    df = fetch_ohlcv(symbol=symbol, period="5y", interval="1d", cfg=YahooConfig())

    # slice by timeframe
    df = df.sort_index()
    if tf == "1d":
        df = df.tail(60)
    elif tf == "1m":
        df = df.tail(120)
    elif tf == "1y":
        df = df.tail(260)
    else:  # 5y
        df = df.tail(min(len(df), 5 * 260))

    # indicators + candlestick chart + predicted last point
    predicted_last = None
    try:
        scaler_path = os.path.join(MODEL_DIR, f"{symbol}_scaler_minmax.npz")
        model_path = os.path.join(MODEL_DIR, f"{symbol}_best.h5")
        if os.path.exists(scaler_path) and os.path.exists(model_path):
            from sklearn.preprocessing import MinMaxScaler
            from backend.services.model_ann import load_ann

            model = load_ann(symbol=symbol, model_dir=MODEL_DIR)

            scaler_art = np.load(scaler_path)
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaler.min_ = scaler_art["min_"]
            scaler.scale_ = scaler_art["scale_"]

            close = df["Close"].astype(float).values
            scaled = scaler.transform(close.reshape(-1, 1)).reshape(-1)
            window_size = int(os.getenv("WINDOW_SIZE", "30"))
            if len(scaled) >= window_size:
                window = scaled[-window_size:]
                X_window = window.reshape(1, window_size, 1)
                y_pred_scaled = model.predict(X_window, verbose=0).reshape(-1)
                y_pred = inverse_transform_values(y_pred_scaled, scaler=scaler)
                predicted_last = float(np.asarray(y_pred).reshape(-1)[-1])
    except Exception:
        predicted_last = None

    payload = build_chart_response(symbol=symbol, timeframe=tf, df=df, predicted=np.array([predicted_last]) if predicted_last is not None else None)
    return payload




@app.get("/reports/csv")
def reports_csv() -> Any:
    # Simple sample rows; real implementation can use /stock and prediction pipeline.
    rows = [
        {
            "tanggal": "N/A",
            "kode saham": "N/A",
            "harga open": None,
            "harga high": None,
            "harga low": None,
            "harga close": None,
            "volume": None,
            "hasil prediksi": None,
            "selisih prediksi": None,
            "status naik/turun": None,
        }
    ]
    csv_bytes = export_csv_bytes(rows)

    from fastapi.responses import StreamingResponse

    return StreamingResponse(
        iter([csv_bytes]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="report.csv"'},
    )


@app.get("/reports/pdf")
def reports_pdf() -> Any:
    rows = [
        {
            "tanggal": "N/A",
            "kode saham": "N/A",
            "harga open": None,
            "harga high": None,
            "harga low": None,
            "harga close": None,
            "volume": None,
            "hasil prediksi": None,
            "selisih prediksi": None,
            "status naik/turun": None,
        }
    ]

    pdf_bytes = export_pdf_bytes(
        logo_path=os.getenv("LOGO_PATH"),
        title="LQ45 ANN Predictor Report",
        rows=rows,
        chart_png_bytes=None,
        print_date=None,
    )

    from fastapi.responses import StreamingResponse

    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="report.pdf"'},
    )



if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=True)

