# src/data.py
import os
from pathlib import Path
import pandas as pd
import yfinance as yf
from pandas_market_calendars import get_calendar

# -------------------
# Paths
# -------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# -------------------
# Helpers
# -------------------
def _safe(sym: str) -> str:
    """Make ticker filesystem safe (e.g., ^NSEI -> _NSEI)."""
    return sym.replace("^", "_").replace("/", "_").replace(":", "_")

def _candidate_paths(ticker: str, interval: str):
    suf = "daily" if interval == "1d" else "hourly"
    return [
        DATA_DIR / f"{ticker}_{suf}.csv",
        DATA_DIR / f"{_safe(ticker)}_{suf}.csv",
    ]

# -------------------
# Download
# -------------------
def download_data(tickers, start_date="2015-01-01", end_date=None):
    """
    Download OHLCV data using yfinance and cache as CSVs.
    Creates <TICKER>_daily.csv and <TICKER>_hourly.csv.
    """
    for t in tickers:
        for interval, suf in (("1d","daily"),("1h","hourly")):
            fp = DATA_DIR / f"{_safe(t)}_{suf}.csv"
            if fp.exists() and fp.stat().st_size > 1024:
                print(f"Skip {t} {suf}, already exists")
                continue
            try:
                df = yf.download(t, start=start_date, end=end_date,
                                 interval=interval, progress=False)
                if df is not None and not df.empty:
                    df.to_csv(fp)
                    print(f"Saved {suf} data for {t}")
                else:
                    print(f"{t} {suf}: empty download, skipped")
            except Exception as e:
                print(f"{t} {suf}: download failed: {e}")

# -------------------
# Load
# -------------------
def load_data(ticker: str, interval: str = "1d") -> pd.DataFrame:
    """
    Load CSV for ticker. Handles Yahoo, Stooq, or manually-downloaded CSVs.
    Normalizes columns to: Open, High, Low, Close, Adj Close, Volume
    """
    for fp in _candidate_paths(ticker, interval):
        if fp.exists() and fp.stat().st_size > 0:
            df = pd.read_csv(fp)
            break
    else:
        raise FileNotFoundError(f"No CSV found for {ticker}")

    # Normalize column names (case insensitive)
    rename_map = {}
    for col in df.columns:
        c = col.lower()
        if c.startswith("open"):
            rename_map[col] = "Open"
        elif c.startswith("high"):
            rename_map[col] = "High"
        elif c.startswith("low"):
            rename_map[col] = "Low"
        elif c.startswith("close") and "adj" not in c:
            rename_map[col] = "Close"
        elif c.startswith("adj"):
            rename_map[col] = "Adj Close"
        elif c.startswith("vol"):
            rename_map[col] = "Volume"
        elif c in ("date",):
            rename_map[col] = "Date"
    df = df.rename(columns=rename_map)

    if "Date" not in df.columns:
        raise ValueError(f"No Date column in {fp}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()

    # Ensure all required columns exist
    for req in ["Open","High","Low","Close","Volume"]:
        if req not in df.columns:
            raise ValueError(f"Missing required column: {req} in {fp}")

    return df

# -------------------
# Calendar + Fill
# -------------------
def _calendar_for(ticker: str):
    try:
        if ticker.endswith(".NS"):
            return get_calendar("NSE")
        return get_calendar("NYSE")
    except Exception:
        return None

def fill_missing_dates(df: pd.DataFrame, ticker: str, freq_business: str = "B") -> pd.DataFrame:
    """Reindex to trading/business days, ffill prices, zero-fill volume."""
    if df.empty:
        raise ValueError("fill_missing_dates: empty input")
    start, end = df.index.min(), df.index.max()
    if pd.isna(start) or pd.isna(end):
        raise ValueError("fill_missing_dates: invalid index (NaT)")

    cal = _calendar_for(ticker)
    if cal:
        try:
            idx = cal.valid_days(start_date=start, end_date=end).tz_localize(None)
        except Exception:
            idx = pd.date_range(start, end, freq=freq_business)
    else:
        idx = pd.date_range(start, end, freq=freq_business)

    out = df.reindex(idx)
    for c in [c for c in ("Open","High","Low","Close","Adj Close") if c in out.columns]:
        out[c] = out[c].ffill()
    if "Volume" in out.columns:
        out["Volume"] = out["Volume"].fillna(0)
    return out
