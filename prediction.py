from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from tensorflow import keras

from feature_engineering import _assign_season_pk
from preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_preprocessor


@dataclass
class PricingInput:
    product_name: str
    category: str = "General Retail"
    city: str = "Islamabad"
    historical_price: Optional[float] = None
    average_competitor_price: Optional[float] = None
    competitor_count: Optional[int] = None
    previous_period_sales: Optional[float] = None
    product_cost: Optional[float] = None
    min_profit_margin: float = 0.15
    month: Optional[int] = None


class PricingService:
    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.model_path = self.artifacts_dir / "best_model.keras"
        self.preprocessor_path = self.artifacts_dir / "preprocessor.joblib"
        self.model: Optional[keras.Model] = None
        self.preprocessor: Any = None
        self._load_if_available()

    def _load_if_available(self) -> None:
        if self.model_path.exists() and self.preprocessor_path.exists():
            self.model = keras.models.load_model(self.model_path)
            self.preprocessor = load_preprocessor(str(self.preprocessor_path))

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.preprocessor is not None

    def predict(self, payload: PricingInput) -> Dict[str, Any]:
        if not self.is_ready:
            return {
                "status": "insufficient_information",
                "message": "Trained model or preprocessor artifacts not found. Run train.py first.",
                "product": payload.product_name,
            }

        if payload.historical_price is None or payload.average_competitor_price is None:
            return {
                "status": "insufficient_information",
                "message": "Provide both historical_price and average_competitor_price (in PKR) for a market-supported prediction.",
                "product": payload.product_name,
            }

        if payload.historical_price <= 0 or payload.average_competitor_price <= 0:
            return {
                "status": "insufficient_information",
                "message": "historical_price and average_competitor_price must be positive PKR values.",
                "product": payload.product_name,
            }

        month = payload.month or datetime.now().month
        season = _assign_season_pk(month)
        prev_sales = float(payload.previous_period_sales) if payload.previous_period_sales is not None else 10.0
        comp_count = int(payload.competitor_count) if payload.competitor_count is not None else 1

        spread_ratio = float(payload.historical_price) / float(payload.average_competitor_price)
        log_sales = float(np.log1p(max(prev_sales, 0.0)))

        row_df = pd.DataFrame(
            [
                {
                    "historical_price": float(payload.historical_price),
                    "average_competitor_price": float(payload.average_competitor_price),
                    "competitor_count": float(comp_count),
                    "previous_period_sales": float(prev_sales),
                    "price_spread_ratio": spread_ratio,
                    "log_previous_sales": log_sales,
                    "month": int(month),
                    "category": payload.category.strip() or "General Retail",
                    "city": payload.city.strip() or "Pakistan",
                    "seasonality": season,
                }
            ]
        )

        X_transformed = self.preprocessor.transform(row_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]).astype(np.float32)
        raw_pred = float(self.model.predict(X_transformed, verbose=0).reshape(-1)[0])
        predicted_market_price = max(1.0, round(raw_pred, 2))

        recommended_selling_price = predicted_market_price
        cost_floor: Optional[float] = None
        if payload.product_cost is not None and payload.product_cost > 0:
            cost_floor = round(float(payload.product_cost) * (1.0 + max(0.0, payload.min_profit_margin)), 2)
            recommended_selling_price = round(max(predicted_market_price, cost_floor), 2)

        profit_estimate = (
            round(recommended_selling_price - float(payload.product_cost), 2)
            if payload.product_cost is not None and payload.product_cost > 0
            else None
        )

        if prev_sales >= 100:
            demand_level = "High"
        elif prev_sales >= 25:
            demand_level = "Moderate"
        else:
            demand_level = "Low"

        if recommended_selling_price > float(payload.average_competitor_price) * 1.10:
            market_status = "Above Competitor Average"
        elif recommended_selling_price < float(payload.average_competitor_price) * 0.90:
            market_status = "Below Competitor Average"
        else:
            market_status = "Competitive"

        market_range = {
            "low_pkr": round(min(predicted_market_price, float(payload.average_competitor_price)) * 0.95, 2),
            "high_pkr": round(max(predicted_market_price, float(payload.average_competitor_price)) * 1.05, 2),
        }

        return {
            "status": "ok",
            "product": payload.product_name,
            "city": payload.city,
            "category": payload.category,
            "seasonality": season,
            "predicted_market_price": predicted_market_price,
            "recommended_selling_price": recommended_selling_price,
            "market_price_range": market_range,
            "cost_floor_price": cost_floor,
            "demand_level": demand_level,
            "profit_estimate": profit_estimate,
            "market_status": market_status,
        }
