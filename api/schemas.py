"""Request and response formats of the API (validated by Pydantic)."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

# Exactly the options of the frontend's "Product category" dropdown.
Category = Literal["Clothing", "Food & Beverage", "Beauty & Personal Care", "Home & Living",
                   "Electronics", "Accessories", "Other"]


class PredictRequest(BaseModel):
    """Fields match the inputs of the PricePilot frontend form."""

    product_name: str = Field(..., min_length=1, max_length=120, description="Product name")
    product_category: Category = Field(..., description="Frontend category")
    unit_cost: float = Field(..., gt=0, description="Unit production or purchase cost (PKR)")
    labour_salary: float = Field(0, ge=0, description="Monthly labour salary (PKR)")
    available_stock: float = Field(0, ge=0, description="Units in stock")
    restock_days: float = Field(14, ge=1, description="Restocking time in days")
    marketing_active: bool = Field(False, description="Marketing status (not used by the model)")
    competitor_price: Optional[float] = Field(None, gt=0, description="Observed competitor price (PKR)")
    competitor_prices: Optional[List[float]] = Field(None, max_length=50,
                                                     description="Extra competitor prices (PKR)")
    weekly_sales: Optional[float] = Field(None, ge=0, description="Average weekly units from sales history")
    month: Optional[int] = Field(None, ge=1, le=12, description="Month to price for (default: current month)")

    @field_validator("competitor_prices")
    @classmethod
    def prices_must_be_positive(cls, value):
        if value is not None and any(p <= 0 for p in value):
            raise ValueError("competitor prices must be greater than 0")
        return value

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "product_name": "Summer Kurti",
                "product_category": "Clothing",
                "unit_cost": 1500,
                "labour_salary": 30000,
                "available_stock": 20,
                "restock_days": 14,
                "marketing_active": False,
                "competitor_price": 2800,
                "weekly_sales": 12,
            }]
        }
    }


class PriceRange(BaseModel):
    low: int
    high: int


class PredictResponse(BaseModel):
    status: Literal["ok", "insufficient_market_data"]
    product: str
    category: str
    model_category_group: str
    month: str
    predicted_market_price: Optional[int]
    market_price_range: Optional[PriceRange]
    recommended_selling_price: Optional[int]
    demand_level: str
    demand_basis: str
    profit_estimate: Optional[float]
    profit_margin_percent: Optional[float]
    estimated_monthly_profit: Optional[float]
    market_status: str
    competitor_summary: dict
    cost_breakdown: dict
    explanation: str
    warnings: List[str]
    model: dict
