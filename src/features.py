# src/features.py
import pandas as pd
import numpy as np
import talib as ta
import holidays
from datetime import datetime

def create_features(df, ticker, target_horizon=1):
    """
    Create features for stock prediction
    Returns dataframe with engineered features and target
    """
    df = df.copy()

    # Ensure required columns exist
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Returns
    df["returns"] = df["Close"].pct_change()
    df["log_returns"] = np.log(df["Close"] / df["Close"].shift(1))

    # Rolling stats
    df["rolling_mean_7"] = df["Close"].rolling(7).mean()
    df["rolling_mean_21"] = df["Close"].rolling(21).mean()
    df["rolling_std_7"] = df["Close"].rolling(7).std()
    df["rolling_std_21"] = df["Close"].rolling(21).std()

    # RSI
    df["rsi_14"] = ta.RSI(df["Close"], timeperiod=14)

    # MACD
    macd, macd_signal, macd_hist = ta.MACD(
        df["Close"], fastperiod=12, slowperiod=26, signalperiod=9
    )
    df["macd"] = macd
    df["macd_signal"] = macd_signal
    df["macd_hist"] = macd_hist

    # Stochastic
    stoch_k, stoch_d = ta.STOCH(
        df["High"], df["Low"], df["Close"],
        fastk_period=14, slowk_period=3, slowd_period=3
    )
    df["stoch_k"] = stoch_k
    df["stoch_d"] = stoch_d

    # ATR
    df["atr_14"] = ta.ATR(df["High"], df["Low"], df["Close"], timeperiod=14)

    # Bollinger Bands
    bb_upper, bb_middle, bb_lower = ta.BBANDS(df["Close"], timeperiod=20)
    df["bb_upper"] = bb_upper
    df["bb_middle"] = bb_middle
    df["bb_lower"] = bb_lower
    df["bb_pct"] = (df["Close"] - bb_lower) / (bb_upper - bb_lower)

    # Volume features
    df["volume_ma_7"] = df["Volume"].rolling(7).mean()
    df["volume_ma_21"] = df["Volume"].rolling(21).mean()
    df["volume_roc"] = df["Volume"].pct_change()

    # Volatility
    df["realized_vol_7"] = df["returns"].rolling(7).std()
    df["realized_vol_21"] = df["returns"].rolling(21).std()

    # Calendar features
    df = add_calendar_features(df, ticker)

    # Lag features (avoid lookahead bias)
    for col in df.columns:
        if col not in ["Date", "timestamp", "target"]:
            df[col] = df[col].shift(1)

    # Target (N-day ahead close)
    df["target"] = df["Close"].shift(-target_horizon)

    # Ensure all features are numeric
    feature_cols = [c for c in df.columns if c != "target"]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    # Drop NaNs
    df = df.dropna()

    return df

def add_calendar_features(df, ticker):
    """Add calendar-based features"""
    df = df.copy()
    if ticker.endswith(".NS"):
        country_holidays = holidays.India()
    else:
        country_holidays = holidays.US()

    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["quarter"] = df.index.quarter
    df["year"] = df.index.year
    df["is_month_end"] = df.index.is_month_end.astype(int)
    df["is_quarter_end"] = df.index.is_quarter_end.astype(int)
    df["is_year_end"] = df.index.is_year_end.astype(int)
    df["is_holiday"] = df.index.map(lambda x: x in country_holidays).astype(int)

    # One-hot encode with numeric dtype
    df = pd.get_dummies(
        df,
        columns=["day_of_week", "month"],
        prefix=["dow", "month"],
        dtype="int8"   # <-- ensures no object dtype
    )
    return df

def prepare_features_target(df):
    """Separate features and target"""
    X = df.drop(columns=["target"])
    X = X.select_dtypes(include=[np.number]).astype(float)  # keep only numeric
    y = df["target"].astype(float)
    return X, y
