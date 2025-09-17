# src/models.py
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import xgboost as xgb
from lightgbm import LGBMRegressor
import lightgbm as lgb
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
import optuna
import joblib


# -------------------------
# Baselines
# -------------------------
class NaiveBaseline(BaseEstimator, RegressorMixin):
    """Predict last observed value."""
    def __init__(self):
        self.last_value = None

    def fit(self, X, y):
        self.last_value = y.iloc[-1] if hasattr(y, "iloc") else y[-1]
        return self

    def predict(self, X):
        return np.full(len(X), self.last_value)


class SeasonalNaive(BaseEstimator, RegressorMixin):
    """Predict average of last season window."""
    def __init__(self, seasonality=252):
        self.seasonality = seasonality
        self.history = None

    def fit(self, X, y):
        self.history = y.values if hasattr(y, "values") else y
        return self

    def predict(self, X):
        if len(self.history) < self.seasonality:
            return np.full(len(X), float(np.mean(self.history)))
        return np.full(len(X), float(np.mean(self.history[-self.seasonality:])))


class SMAModel(BaseEstimator, RegressorMixin):
    """Predict last SMA of target."""
    def __init__(self, window=20):
        self.window = window
        self.sma = None

    def fit(self, X, y):
        self.sma = float(y.rolling(window=self.window).mean().iloc[-1])
        return self

    def predict(self, X):
        return np.full(len(X), self.sma)


# -------------------------
# XGBoost
# -------------------------
def train_xgboost(X_train, y_train, X_val, y_val, n_trials=50):
    """Train XGBoost with Optuna."""
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            "random_state": 42,
            "n_jobs": -1,
            "tree_method": "hist",
        }
        model = xgb.XGBRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=50,
            verbose=False,
        )
        pred = model.predict(X_val)
        return float(mean_absolute_error(y_val, pred))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial.params
    best.update({"random_state": 42, "n_jobs": -1, "tree_method": "hist"})
    model = xgb.XGBRegressor(**best)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=50,
        verbose=False,
    )
    return model, study.best_value


# -------------------------
# LightGBM (version-safe)
# -------------------------
def train_lightgbm(X_train, y_train, X_val, y_val, n_trials=50):
    """Train LightGBM with Optuna. Uses callbacks to avoid API mismatch."""
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            "random_state": 42,
            "n_jobs": -1,
        }
        model = LGBMRegressor(**params)
        # Prefer callbacks-based early stopping
        try:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="l1",
                verbose=False,
                callbacks=[lgb.early_stopping(50, verbose=False)]
            )
        except TypeError:
            # Older versions without callbacks
            model.fit(X_train, y_train)
        pred = model.predict(X_val)
        return float(mean_absolute_error(y_val, pred))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial.params
    best.update({"random_state": 42, "n_jobs": -1})
    model = LGBMRegressor(**best)
    try:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="l1",
            verbose=False,
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
    except TypeError:
        model.fit(X_train, y_train)
    return model, study.best_value


# -------------------------
# Prophet / ARIMA
# -------------------------
def train_prophet(df, horizon):
    """Fit Prophet on Close."""
    prophet_df = df.reset_index()[["Date", "Close"]].rename(columns={"Date": "ds", "Close": "y"})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                changepoint_prior_scale=0.05)
    m.fit(prophet_df)
    return m


def train_arima(df, order=(5, 1, 0)):
    """Fit ARIMA on Close."""
    m = ARIMA(df["Close"], order=order)
    return m.fit()


# -------------------------
# Metrics
# -------------------------
def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    smape = float(100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred))))
    return {"MAE": float(mae), "RMSE": rmse, "R2": float(r2), "sMAPE": smape}
