# src/api.py
from pathlib import Path
from typing import Optional, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.infer import predict_future
from src.backtest import run_backtest

app = FastAPI(title="Stock Price Predictor API")

# CORS: allow localhost and 127.0.0.1 on any port
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"


# ---------- helpers ----------
def _to_native(x: Any):
    """Recursively convert NumPy scalars/arrays to Python types."""
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {k: _to_native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_native(v) for v in x]
    return x


def load_metrics(symbol: str, horizon_days: int) -> Optional[dict]:
    p = REPORTS_DIR / f"metrics_{symbol}_h{horizon_days}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col=0)
    if df.empty:
        return None
    best = df.sort_values("MAE").iloc[0]
    name = df.sort_values("MAE").index[0]
    return {
        "best_model": name,
        "MAE": float(best["MAE"]),
        "RMSE": float(best["RMSE"]),
        "R2": float(best["R2"]),
        "sMAPE": float(best["sMAPE"]),
    }


# ---------- models ----------
class PredictionResponse(BaseModel):
    symbol: str
    horizon_days: int
    asof: str
    prediction: dict
    latest_features: dict
    model: str
    metrics_snapshot: dict


class BacktestResponse(BaseModel):
    symbol: str
    horizon_days: int
    cost_bps: float
    probability_threshold: float
    results: dict


# ---------- endpoints ----------
@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/schema")
async def schema():
    return {
        "features": [
            "returns", "log_returns", "rolling_mean_7", "rolling_mean_21",
            "rsi_14", "macd", "macd_signal", "stoch_k", "stoch_d", "atr_14",
            "bb_upper", "bb_middle", "bb_lower", "bb_pct", "volume_ma_7",
            "volume_ma_21", "volume_roc", "realized_vol_7", "realized_vol_21",
            "dow_*", "month_*", "is_holiday", "is_month_end",
        ],
        "horizons": [1, 3, 5, 7, 14, 30],
    }


@app.get("/predict")
async def predict(symbol: str, horizon_days: int = 1):
    try:
        result = predict_future(symbol, horizon_days)

        # convert all numpy types to native
        pred = {
            "close": float(result["prediction"]),
            "pi_low": float(result["pi_low"]),
            "pi_high": float(result["pi_high"]),
        }
        latest_feats = _to_native(result["latest_features"])

        m = load_metrics(symbol, horizon_days)
        model_name = m["best_model"] if m else "unknown"
        metrics_snapshot = m or {"MAE": None, "RMSE": None, "R2": None, "sMAPE": None}

        return PredictionResponse(
            symbol=symbol,
            horizon_days=horizon_days,
            asof=str(result["asof_date"]),
            prediction=pred,
            latest_features=latest_feats,
            model=model_name,
            metrics_snapshot=metrics_snapshot,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def metrics(symbol: str, horizon_days: int):
    m = load_metrics(symbol, horizon_days)
    if not m:
        raise HTTPException(status_code=404, detail="Metrics not found")
    return {"symbol": symbol, "horizon_days": horizon_days, **m}


@app.get("/backtest")
async def backtest(
    symbol: str,
    horizon_days: int = 1,
    cost_bps: float = 10.0,
    probability_threshold: float = 0.55,
):
    try:
        results = run_backtest(symbol, horizon_days, cost_bps, probability_threshold)
        return BacktestResponse(
            symbol=symbol,
            horizon_days=horizon_days,
            cost_bps=cost_bps,
            probability_threshold=probability_threshold,
            results=_to_native(results),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
