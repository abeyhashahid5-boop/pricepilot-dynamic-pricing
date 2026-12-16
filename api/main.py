from __future__ import annotations

from pathlib import Path
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from prediction import PricingInput, PricingService

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
service = PricingService(artifacts_dir=ARTIFACTS_DIR)

app = FastAPI(
    title="PricePilot Pakistan Pricing API",
    version="0.1.0",
    description="Market-supported price recommendations in PKR using a TensorFlow/Keras MLP.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    product_name: str = Field(..., min_length=1, examples=["Summer Kurti"])
    category: str = Field(default="Clothing", examples=["Clothing"])
    city: str = Field(default="Islamabad", examples=["Islamabad"])
    historical_price: Optional[float] = Field(default=None, gt=0, examples=[2500.0])
    average_competitor_price: Optional[float] = Field(default=None, gt=0, examples=[2700.0])
    competitor_count: Optional[int] = Field(default=None, ge=0, examples=[12])
    previous_period_sales: Optional[float] = Field(default=None, ge=0, examples=[85.0])
    product_cost: Optional[float] = Field(default=None, gt=0, examples=[1800.0])
    min_profit_margin: float = Field(default=0.15, ge=0.0, le=5.0, examples=[0.15])
    month: Optional[int] = Field(default=None, ge=1, le=12, examples=[6])


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "model_loaded": service.is_ready,
        "artifacts_dir": str(ARTIFACTS_DIR),
    }


@app.post("/predict")
def predict_price(req: PredictRequest) -> dict:
    payload = PricingInput(
        product_name=req.product_name,
        category=req.category,
        city=req.city,
        historical_price=req.historical_price,
        average_competitor_price=req.average_competitor_price,
        competitor_count=req.competitor_count,
        previous_period_sales=req.previous_period_sales,
        product_cost=req.product_cost,
        min_profit_margin=req.min_profit_margin,
        month=req.month,
    )
    return service.predict(payload)
