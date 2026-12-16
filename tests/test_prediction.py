"""Tests for the prediction service with the real trained model."""


def test_prediction_with_competitor_price(predictor, kurti_request):
    result = predictor.predict(kurti_request)
    assert result["status"] == "ok"
    price = result["predicted_market_price"]
    assert price > 0
    assert result["market_price_range"]["low"] <= price <= result["market_price_range"]["high"]
    # The market price must stay close to the observed competitor price (within 20%)
    assert 0.8 * 2800 <= price <= 1.2 * 2800
    assert result["recommended_selling_price"] >= result["cost_breakdown"]["minimum_viable_price"]
    for key in ["product", "predicted_market_price", "recommended_selling_price",
                "demand_level", "profit_estimate", "market_status"]:
        assert key in result


def test_no_competitor_price_gives_insufficient_data(predictor, kurti_request):
    kurti_request["competitor_price"] = None
    result = predictor.predict(kurti_request)
    assert result["status"] == "insufficient_market_data"
    assert result["predicted_market_price"] is None
    assert result["recommended_selling_price"] is None
    assert result["cost_breakdown"]["minimum_viable_price"] > 0


def test_cost_above_market_is_not_competitive(predictor, kurti_request):
    kurti_request["unit_cost"] = 5000           # far above the Rs 2,800 market
    result = predictor.predict(kurti_request)
    assert result["market_status"] == "Not competitive"
    assert result["recommended_selling_price"] >= result["cost_breakdown"]["minimum_viable_price"]
    assert result["warnings"]


def test_accessories_uses_other_group(predictor, kurti_request):
    kurti_request["product_category"] = "Accessories"
    result = predictor.predict(kurti_request)
    assert result["model_category_group"] == "Other"
    assert any("Accessories" in w for w in result["warnings"])


def test_multiple_competitor_prices_widen_range(predictor, kurti_request):
    kurti_request["competitor_price"] = None
    kurti_request["competitor_prices"] = [2500, 2800, 3200]
    result = predictor.predict(kurti_request)
    assert result["competitor_summary"]["count"] == 3
    assert result["market_price_range"]["low"] <= 2500
    assert result["market_price_range"]["high"] >= 3200


def test_network_returns_ordered_low_typical_high(predictor):
    row = {"ref_median_price": 1000.0, "ref_min_price": 1000.0, "ref_max_price": 1000.0,
           "ref_order_count": 1, "ref_gap_months": 1, "prev_month_units": float("nan"),
           "category_group": "Clothing", "month": 11}
    low, typical, high = predictor._predict_quantiles(row)
    assert low <= typical <= high


def test_sales_history_changes_labour_allocation(predictor, kurti_request):
    with_history = predictor.predict(kurti_request)
    kurti_request["weekly_sales"] = None
    without_history = predictor.predict(kurti_request)
    assert with_history["cost_breakdown"]["monthly_units_basis"] != without_history["cost_breakdown"]["monthly_units_basis"]
    assert with_history["estimated_monthly_profit"] is not None
    assert without_history["estimated_monthly_profit"] is None
