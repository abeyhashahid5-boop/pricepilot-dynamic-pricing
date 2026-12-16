"""
Step 7 - Prediction service (used by the FastAPI backend).

What happens for one request:
  1. Map the frontend category to the model's category group.
  2. Work out the seasonal demand level for that category and month.
  3. Work out the effective unit cost (unit cost + labour per unit).
  4. If no competitor price was given, stop and report "insufficient market
     data" (the model never invents a market price).
  5. Build the same features used in training, encode them with the saved
     preprocessor, and let the trained MLP predict three log price changes:
     low (10th percentile), typical (median) and high (90th percentile).
  6. Convert back to rupees and apply the cost and margin rules to produce
     the recommended selling price.
"""
import json
import math
import os
import threading
from datetime import datetime, timedelta, timezone

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

import config
import model as _model_module  # noqa: F401  (registers the custom Keras layer/loss for loading)
from preprocessing import Preprocessor, make_feature_frame

PAKISTAN_TIME = timezone(timedelta(hours=5))   # PKT, no daylight saving
MONTH_NAMES = ["", "January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]


def round_price(value, minimum=None):
    """Round to a shop-friendly price (Rs 10 steps above 1,000, Rs 5 above 100)."""
    step = 10 if value >= 1000 else 5 if value >= 100 else 1
    rounded = round(value / step) * step
    if minimum is not None and rounded < minimum:
        rounded = math.ceil(minimum / step) * step
    return int(rounded)


def rupees(value):
    return f"Rs {value:,.0f}"


class PricePredictor:
    def __init__(self):
        import keras  # imported here so tests of other modules stay fast

        for path in [config.MODEL_FILE, config.PREPROCESSOR_FILE, config.MARKET_REFERENCE_FILE,
                     config.MODEL_METADATA_FILE]:
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing. Run train.py (and evaluate.py) first.")
        self.model = keras.models.load_model(config.MODEL_FILE, compile=False)
        self.preprocessor = Preprocessor.load(config.PREPROCESSOR_FILE)
        self.reference = json.loads(config.MARKET_REFERENCE_FILE.read_text())
        self.metadata = json.loads(config.MODEL_METADATA_FILE.read_text())
        self.test_metrics = (json.loads(config.TEST_METRICS_FILE.read_text())
                             if config.TEST_METRICS_FILE.exists() else None)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def model_info(self):
        info = {
            "model": self.metadata.get("model_name"),
            "framework": self.metadata.get("framework"),
            "trained_at_utc": self.metadata.get("trained_at_utc"),
            "dataset": self.metadata.get("dataset"),
            "selected_config": self.metadata.get("selected_config"),
            "features": {"numeric": self.metadata.get("numeric_features"),
                         "categorical": self.metadata.get("categorical_features")},
            "validation_metrics": self.metadata.get("validation_metrics"),
            "validation_naive_baseline": self.metadata.get("validation_naive_baseline"),
        }
        if self.test_metrics:
            info["test_metrics"] = self.test_metrics.get("mlp")
            info["test_baseline_constant_range"] = self.test_metrics.get("baseline_constant_range")
            info["test_naive_baseline"] = self.test_metrics.get("naive_baseline_repeat_reference_price")
        return info

    def _predict_quantiles(self, row):
        """Return (low, typical, high) log price changes for one request."""
        inputs = self.preprocessor.transform(make_feature_frame(pd.DataFrame([row])))
        with self._lock:
            output = self.model(inputs, training=False)
        low, typical, high = (float(v) for v in np.asarray(output).reshape(-1)[:3])
        return low, typical, high

    # ------------------------------------------------------------------
    def predict(self, request):
        warnings = []
        category = request["product_category"]
        model_group = config.FRONTEND_TO_MODEL_GROUP.get(category, "Other")
        if category == "Accessories":
            warnings.append("The training data has no separate Accessories category, "
                            "so the model used its 'Other' group.")
        month = int(request.get("month") or datetime.now(PAKISTAN_TIME).month)

        # -- demand outlook (seasonal index from real orders) -----------
        demand = self.reference["seasonal_demand_index"].get(model_group, {}).get(str(month))
        if demand:
            demand_level = demand["level"]
            demand_basis = (f"{MONTH_NAMES[month]} demand for {model_group} is {demand['index']:.2f}x an "
                            f"average month (completed orders, FY2016-17 and FY2017-18).")
        else:
            demand_level, demand_basis = "Unknown", "No seasonal demand data for this category."

        # -- costs ------------------------------------------------------
        unit_cost = float(request["unit_cost"])
        salary = float(request.get("labour_salary") or 0)
        weekly_sales = request.get("weekly_sales")
        has_sales_history = weekly_sales is not None and weekly_sales > 0
        if has_sales_history:
            monthly_units = float(weekly_sales) * config.WEEKS_PER_MONTH
            units_basis = "your uploaded sales history"
        else:
            stock = float(request.get("available_stock") or 0)
            restock_days = max(1.0, float(request.get("restock_days") or 14))
            monthly_units = max(1.0, stock * 7 / restock_days * 0.7) * config.WEEKS_PER_MONTH
            units_basis = "an estimate from stock and restocking time (same rule as the frontend)"
        labour_per_unit = salary / max(1.0, monthly_units)
        effective_cost = unit_cost + labour_per_unit
        minimum_viable_price = effective_cost * (1 + config.MIN_MARGIN)
        cost_breakdown = {
            "unit_cost": round(unit_cost, 2),
            "labour_per_unit": round(labour_per_unit, 2),
            "effective_unit_cost": round(effective_cost, 2),
            "minimum_margin_percent": round(config.MIN_MARGIN * 100, 1),
            "minimum_viable_price": round(minimum_viable_price, 2),
            "monthly_units_used": round(monthly_units, 1),
            "monthly_units_basis": units_basis,
        }

        base = {
            "product": request["product_name"],
            "category": category,
            "model_category_group": model_group,
            "month": MONTH_NAMES[month],
            "demand_level": demand_level,
            "demand_basis": demand_basis,
            "cost_breakdown": cost_breakdown,
            "model": self._model_summary(),
        }

        # -- current market evidence -----------------------------------
        prices = [float(p) for p in ([request.get("competitor_price")] + list(request.get("competitor_prices") or []))
                  if p is not None and float(p) > 0]
        if not prices:
            return {
                "status": "insufficient_market_data",
                **base,
                "predicted_market_price": None,
                "market_price_range": None,
                "recommended_selling_price": None,
                "profit_estimate": None,
                "profit_margin_percent": None,
                "estimated_monthly_profit": None,
                "market_status": "Insufficient market data",
                "competitor_summary": {"count": 0},
                "explanation": ("No current market price was provided. Enter at least one competitor price for "
                                "this product (for example from Daraz or nearby shops). The model needs a real "
                                "market observation and will not guess a market price without one. Your minimum "
                                f"viable price is {rupees(minimum_viable_price)} (cost + labour + "
                                f"{config.MIN_MARGIN:.0%} margin)."),
                "warnings": warnings,
            }

        ref_median, ref_min, ref_max = float(np.median(prices)), min(prices), max(prices)
        row = {
            "ref_median_price": ref_median, "ref_min_price": ref_min, "ref_max_price": ref_max,
            "ref_order_count": len(prices), "ref_gap_months": 1,
            "prev_month_units": monthly_units if has_sales_history else np.nan,
            "category_group": model_group, "month": month,
        }
        q_low, q_typical, q_high = self._predict_quantiles(row)
        market_price = ref_median * math.exp(q_typical)
        # 80% range from the network; never narrower than the competitor prices themselves
        range_low = min(ref_median * math.exp(q_low), ref_min)
        range_high = max(ref_median * math.exp(q_high), ref_max)
        drop_percent = (1 - range_low / ref_median) * 100

        # -- business rules ---------------------------------------------
        if market_price >= minimum_viable_price:
            recommended = round_price(market_price)
            if recommended < minimum_viable_price:
                recommended = round_price(minimum_viable_price, minimum=minimum_viable_price)
            market_status = "Competitive"
            rule = "The predicted market price covers your costs and minimum margin, so the recommendation follows the market."
        elif minimum_viable_price <= range_high:
            recommended = round_price(minimum_viable_price, minimum=minimum_viable_price)
            market_status = "Cost-constrained"
            rule = ("The predicted market price is below your cost plus minimum margin, so the price was raised to "
                    "your minimum viable price, which is still inside the market range.")
        else:
            recommended = round_price(minimum_viable_price, minimum=minimum_viable_price)
            market_status = "Not competitive"
            rule = "Your cost plus minimum margin is above the whole market range."
            warnings.append("At your current cost you cannot match the market without a loss. Consider reducing "
                            "cost, changing supplier, or differentiating the product.")

        profit = recommended - effective_cost
        if drop_percent >= 10:
            warnings.append(f"Sale-season risk: in {MONTH_NAMES[month]}, {model_group} prices in the training data "
                            f"often fell during sales. The low end of the range is {drop_percent:.0f}% below the "
                            "competitor price.")
        if not has_sales_history:
            warnings.append("No sales history uploaded: the model predicted without last month's sales.")
        if len(prices) == 1:
            warnings.append("Based on a single competitor price. More competitor prices give a more reliable estimate.")

        explanation = (
            f"Using {len(prices)} competitor price{'s' if len(prices) > 1 else ''} (median {rupees(ref_median)}), "
            f"the trained network expects this {model_group} product to sell around {rupees(market_price)} in "
            f"{MONTH_NAMES[month]}, most likely between {rupees(range_low)} and {rupees(range_high)}. {rule} "
            f"Recommended price {rupees(recommended)} leaves {rupees(profit)} profit per unit after cost and labour."
        )
        return {
            "status": "ok",
            **base,
            "predicted_market_price": int(round(market_price)),
            "market_price_range": {"low": int(round(range_low)), "high": int(round(range_high))},
            "recommended_selling_price": recommended,
            "profit_estimate": round(profit, 2),
            "profit_margin_percent": round(profit / recommended * 100, 1),
            "estimated_monthly_profit": round(profit * monthly_units, 0) if has_sales_history else None,
            "market_status": market_status,
            "competitor_summary": {"count": len(prices), "median": ref_median, "min": ref_min, "max": ref_max},
            "explanation": explanation,
            "warnings": warnings,
        }

    def _model_summary(self):
        summary = {
            "type": "TensorFlow/Keras MLP",
            "trained_at_utc": self.metadata.get("trained_at_utc"),
            "inputs_not_used_by_model": ["marketing status (the training data has no marketing information)",
                                         "product name (dataset names are mostly seller codes)"],
        }
        if self.test_metrics:
            summary["test_mae_pkr"] = self.test_metrics["mlp"]["mae_pkr"]
            summary["test_mape_percent"] = self.test_metrics["mlp"]["mape_percent"]
            summary["test_range_coverage"] = self.test_metrics["mlp"]["coverage_80"]
        return summary
