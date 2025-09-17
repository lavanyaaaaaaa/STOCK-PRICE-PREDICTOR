# tests/test_features.py
import pytest
import pandas as pd
from src.features import create_features, add_calendar_features

def test_create_features():
    # Create test data
    dates = pd.date_range('2020-01-01', '2020-01-10')
    df = pd.DataFrame({
        'Open': range(100, 110),
        'High': range(105, 115),
        'Low': range(95, 105),
        'Close': range(100, 110),
        'Volume': range(1000, 1010)
    }, index=dates)
    
    features_df = create_features(df, 'AAPL', target_horizon=1)
    assert 'target' in features_df.columns
    assert 'rsi_14' in features_df.columns
    assert features_df.isna().sum().sum() == 0

def test_calendar_features():
    dates = pd.date_range('2020-01-01', '2020-01-10')
    df = pd.DataFrame(index=dates)
    df = add_calendar_features(df, 'AAPL')
    
    assert 'day_of_week' in df.columns
    assert 'month' in df.columns
    assert 'is_holiday' in df.columns