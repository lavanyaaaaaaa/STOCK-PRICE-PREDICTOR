# src/infer.py
import joblib
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

from src.data import load_data
from src.features import create_features

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

def load_model(ticker, horizon):
    """Load trained model for ticker and horizon"""
    model_path = os.path.join(MODELS_DIR, f"{ticker}_horizon_{horizon}.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No model found for {ticker} horizon {horizon}")
    
    return joblib.load(model_path)

def predict_future(ticker, horizon_days):
    """Predict future price for given ticker and horizon"""
    # Load data
    df = load_data(ticker)
    
    # Load model
    model = load_model(ticker, horizon_days)
    
    # Create features for prediction
    df_features = create_features(df, ticker, target_horizon=horizon_days)
    
    # Get the most recent data point for prediction
    latest_data = df_features.iloc[-1:]
    X_pred = latest_data.drop(['target'], axis=1, errors='ignore')
    
    # Make prediction
    if hasattr(model, 'predict'):
        # Scikit-learn style model
        prediction = model.predict(X_pred)[0]
    elif hasattr(model, 'make_future_dataframe'):
        # Prophet model
        future = model.make_future_dataframe(periods=horizon_days)
        forecast = model.predict(future)
        prediction = forecast['yhat'].iloc[-1]
    else:
        raise ValueError("Unsupported model type")
    
    # Calculate prediction interval (simple approach)
    # For proper PI, we'd need to use model-specific methods
    recent_prices = df['Close'].tail(100)
    volatility = recent_prices.pct_change().std()
    pi_low = prediction * (1 - 2 * volatility * np.sqrt(horizon_days))
    pi_high = prediction * (1 + 2 * volatility * np.sqrt(horizon_days))
    
    # Get latest features for display
    latest_features = X_pred.iloc[-1].to_dict()
    
    return {
        'prediction': prediction,
        'pi_low': pi_low,
        'pi_high': pi_high,
        'latest_features': latest_features,
        'last_close': df['Close'].iloc[-1],
        'asof_date': df.index[-1].strftime('%Y-%m-%d')
    }