"""Shared test setup: make the backend folder importable and load the model once."""
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture(scope="session")
def predictor():
    from prediction import PricePredictor
    return PricePredictor()


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as test_client:   # "with" runs the start-up code that loads the model
        yield test_client


@pytest.fixture
def kurti_request():
    return {
        "product_name": "Summer Kurti",
        "product_category": "Clothing",
        "unit_cost": 1500,
        "labour_salary": 30000,
        "available_stock": 20,
        "restock_days": 14,
        "marketing_active": False,
        "competitor_price": 2800,
        "weekly_sales": 12,
        "month": 6,
    }
