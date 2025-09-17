# tests/test_data.py
import pytest
import pandas as pd
from src.data import download_data, load_data, fill_missing_dates

def test_download_data():
    # Test that download doesn't crash
    download_data(['AAPL'], start_date="2020-01-01", end_date="2020-01-10")
    
def test_load_data():
    df = load_data('AAPL')
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert 'Close' in df.columns

def test_fill_missing_dates():
    df = pd.DataFrame({
        'Close': [100, 101, 102]
    }, index=pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-03']))
    
    filled = fill_missing_dates(df, 'AAPL')
    assert len(filled) >= len(df)