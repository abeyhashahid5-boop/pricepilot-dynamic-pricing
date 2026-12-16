"""Tests for the FastAPI endpoints (uses FastAPI's TestClient, no server needed)."""


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert "validation_metrics" in info and "selected_config" in info


def test_predict_ok(client, kurti_request):
    response = client.post("/predict", json=kurti_request)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["recommended_selling_price"] > 0


def test_predict_without_competitor_price(client, kurti_request):
    kurti_request.pop("competitor_price")
    data = client.post("/predict", json=kurti_request).json()
    assert data["status"] == "insufficient_market_data"


def test_invalid_inputs_are_rejected(client, kurti_request):
    bad_category = dict(kurti_request, product_category="Cars")
    assert client.post("/predict", json=bad_category).status_code == 422
    negative_cost = dict(kurti_request, unit_cost=-5)
    assert client.post("/predict", json=negative_cost).status_code == 422
    bad_prices = dict(kurti_request, competitor_prices=[2500, 0])
    assert client.post("/predict", json=bad_prices).status_code == 422


def test_frontend_is_served_unchanged_plus_connector(client, tmp_path, monkeypatch):
    original = "<html><body><h1>PricePilot</h1><script src=\"app.js\"></script></body></html>"
    (tmp_path / "index.html").write_text(original)
    (tmp_path / "app.js").write_text("console.log('frontend');")
    monkeypatch.setenv("PRICEPILOT_FRONTEND_DIR", str(tmp_path))

    page = client.get("/").text
    assert "PricePilot" in page and "/backend-connector.js" in page
    assert (tmp_path / "index.html").read_text() == original      # file on disk not modified
    assert client.get("/app.js").status_code == 200
    assert client.get("/backend-connector.js").status_code == 200


def test_backend_files_are_not_exposed(client, tmp_path, monkeypatch):
    monkeypatch.setenv("PRICEPILOT_FRONTEND_DIR", str(tmp_path))
    (tmp_path / "secret.py").write_text("x = 1")
    assert client.get("/secret.py").status_code == 404
    assert client.get("/config.py").status_code == 404
