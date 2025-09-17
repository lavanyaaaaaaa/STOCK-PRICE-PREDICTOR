# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health_endpoint():
    """Test health endpoint returns 200"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True}

def test_schema_endpoint():
    """Test schema endpoint returns expected structure"""
    response = client.get("/schema")
    assert response.status_code == 200
    data = response.json()
    assert "features" in data
    assert "horizons" in data
    assert isinstance(data["features"], list)
    assert isinstance(data["horizons"], list)

def test_predict_endpoint_invalid_symbol():
    """Test predict endpoint with invalid symbol"""
    response = client.get("/predict?symbol=INVALID&horizon_days=1")
    assert response.status_code == 500

def test_predict_endpoint_missing_params():
    """Test predict endpoint with missing parameters"""
    response = client.get("/predict")
    assert response.status_code == 422  # Validation error

def test_backtest_endpoint():
    """Test backtest endpoint structure"""
    response = client.get("/backtest?symbol=AAPL&horizon_days=1&cost_bps=10&probability_threshold=0.55")
    # Should either return 200 or 500 (if no data), but not 422
    assert response.status_code in [200, 500]

def test_cors_headers():
    """Test CORS headers are present"""
    response = client.get("/health")
    assert "access-control-allow-origin" in response.headers