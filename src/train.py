# src/train.py
import argparse, os, joblib, numpy as np, pandas as pd
from pathlib import Path
from src.data import load_data, fill_missing_dates
from src.features import create_features, prepare_features_target
from src.models import (
    NaiveBaseline, SeasonalNaive, SMAModel,
    train_xgboost, train_lightgbm, train_prophet,
    calculate_metrics
)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def walk_forward_validation(ticker, horizon, test_size=0.2):
    print(f"Training model for {ticker}, horizon: {horizon} days")

    df = load_data(ticker, interval="1d")
    df = fill_missing_dates(df, ticker)
    if len(df) < 200:
        raise ValueError(f"Not enough rows for {ticker}: {len(df)}")

    df = create_features(df, ticker, target_horizon=horizon)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 200:
        raise ValueError(f"Not enough rows after features for {ticker}: {len(df)}")

    split_idx = int(len(df) * (1 - test_size))
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

    X_train, y_train = prepare_features_target(train_df)
    X_test, y_test = prepare_features_target(test_df)

    models, metrics = {}, {}

    naive = NaiveBaseline(); naive.fit(X_train, y_train)
    metrics["naive"] = calculate_metrics(y_test, naive.predict(X_test))
    models["naive"] = naive

    seasonal = SeasonalNaive(); seasonal.fit(X_train, y_train)
    metrics["seasonal_naive"] = calculate_metrics(y_test, seasonal.predict(X_test))
    models["seasonal_naive"] = seasonal

    sma = SMAModel(window=20); sma.fit(X_train, y_train)
    metrics["sma"] = calculate_metrics(y_test, sma.predict(X_test))
    models["sma"] = sma

    xgb_model, _ = train_xgboost(X_train, y_train, X_test, y_test, n_trials=30)
    metrics["xgboost"] = calculate_metrics(y_test, xgb_model.predict(X_test))
    models["xgboost"] = xgb_model

    lgb_model, _ = train_lightgbm(X_train, y_train, X_test, y_test, n_trials=30)
    metrics["lightgbm"] = calculate_metrics(y_test, lgb_model.predict(X_test))
    models["lightgbm"] = lgb_model

    try:
        prophet_model = train_prophet(train_df, horizon)
        future = prophet_model.make_future_dataframe(periods=len(test_df))
        forecast = prophet_model.predict(future)
        prophet_pred = forecast["yhat"].iloc[-len(test_df):].values
        metrics["prophet"] = calculate_metrics(y_test, prophet_pred)
        models["prophet"] = prophet_model
    except Exception as e:
        print(f"Prophet failed: {e}")
        metrics["prophet"] = {"MAE": np.inf, "RMSE": np.inf, "R2": -np.inf, "sMAPE": np.inf}

    best_name = min(metrics.items(), key=lambda kv: kv[1]["MAE"])[0]
    best_model = models[best_name]

    model_path = MODELS_DIR / f"{ticker}_horizon_{horizon}.joblib"
    joblib.dump(best_model, model_path)

    pd.DataFrame(metrics).T.to_csv(REPORTS_DIR / f"metrics_{ticker}_h{horizon}.csv")
    print(f"Best model: {best_name}  -> {model_path}")
    return best_model, metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=["AAPL","MSFT","TSLA","^NSEI","TCS.NS","RELIANCE.NS"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1,3,5,7,14,30])
    args = ap.parse_args()

    for t in args.tickers:
        for h in args.horizons:
            try:
                walk_forward_validation(t, h)
            except Exception as e:
                print(f"Failed to train {t} horizon {h}: {e}")

if __name__ == "__main__":
    main()
