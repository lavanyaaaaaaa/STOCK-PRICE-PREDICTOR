# tests/test_models.py
import pytest
import numpy as np
import pandas as pd
from src.models import (
    NaiveBaseline, SeasonalNaive, SMAModel,
    calculate_metrics, train_xgboost, train_lightgbm
)

def test_naive_baseline():
    """Test naive baseline model"""
    X = pd.DataFrame({'feature': [1, 2, 3]})
    y = pd.Series([10, 20, 30])
    
    model = NaiveBaseline()
    model.fit(X, y)
    predictions = model.predict(X)
    
    assert len(predictions) == len(X)
    assert np.all(predictions == 30)  # Last value

def test_seasonal_naive():
    """Test seasonal naive model"""
    X = pd.DataFrame({'feature': [1, 2, 3, 4, 5]})
    y = pd.Series([10, 20, 30, 40, 50])
    
    model = SeasonalNaive(seasonality=3)
    model.fit(X, y)
    predictions = model.predict(X)
    
    expected = np.mean([30, 40, 50])  # Average of last 3 values
    assert np.all(predictions == expected)

def test_sma_model():
    """Test SMA model"""
    X = pd.DataFrame({'feature': [1, 2, 3, 4, 5]})
    y = pd.Series([10, 20, 30, 40, 50])
    
    model = SMAModel(window=3)
    model.fit(X, y)
    predictions = model.predict(X)
    
    expected = np.mean([30, 40, 50])  # SMA of last 3 values
    assert np.all(predictions == expected)

def test_calculate_metrics():
    """Test metrics calculation"""
    y_true = np.array([10, 20, 30, 40, 50])
    y_pred = np.array([12, 18, 32, 38, 52])
    
    metrics = calculate_metrics(y_true, y_pred)
    
    assert 'MAE' in metrics
    assert 'RMSE' in metrics
    assert 'R2' in metrics
    assert 'sMAPE' in metrics
    assert isinstance(metrics['MAE'], float)
    assert metrics['MAE'] > 0

def test_xgboost_training():
    """Test XGBoost training function (smoke test)"""
    X_train = np.random.rand(100, 5)
    y_train = np.random.rand(100)
    X_val = np.random.rand(20, 5)
    y_val = np.random.rand(20)
    
    # Should not crash
    model, score = train_xgboost(X_train, y_train, X_val, y_val, n_trials=2)
    assert hasattr(model, 'predict')
    assert isinstance(score, float)

def test_lightgbm_training():
    """Test LightGBM training function (smoke test)"""
    X_train = np.random.rand(100, 5)
    y_train = np.random.rand(100)
    X_val = np.random.rand(20, 5)
    y_val = np.random.rand(20)
    
    # Should not crash
    model, score = train_lightgbm(X_train, y_train, X_val, y_val, n_trials=2)
    assert hasattr(model, 'predict')
    assert isinstance(score, float)