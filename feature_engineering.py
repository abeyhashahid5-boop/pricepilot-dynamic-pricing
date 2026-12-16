from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


def _assign_season_pk(month: int) -> str:
    """Broad Pakistani seasonal grouping based on calendar month."""
    if month in (11, 12, 1, 2):
        return "Winter"
    if month in (3, 4):
        return "Spring"
    if month in (5, 6, 7, 8, 9):
        return "Summer_Monsoon"
    return "Autumn"


def build_market_dataset(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    freq: str = "W",
) -> Tuple[pd.DataFrame, str]:
    """
    Aggregate transactions into market-period observations and construct
    strictly past-looking (leakage-free) features.

    Target column: observed_median_market_price (PKR)
    """
    price_col = mapping["price_col"]
    qty_col = mapping["qty_col"]
    cat_col = mapping["category_col"]
    city_col = mapping["city_col"]
    date_col = mapping["date_col"]
    sku_col = mapping["sku_col"]

    assert price_col is not None and qty_col is not None and cat_col is not None and city_col is not None

    work = df.copy()
    if date_col and date_col in work.columns:
        work["_period"] = pd.to_datetime(work[date_col]).dt.to_period(freq).dt.to_timestamp()
    else:
        work["_period"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(work.index // 500, unit="W")

    agg_spec: Dict[str, Tuple[str, str]] = {
        "observed_median_market_price": (price_col, "median"),
        "mean_observed_price": (price_col, "mean"),
        "min_observed_price": (price_col, "min"),
        "max_observed_price": (price_col, "max"),
        "units_sold": (qty_col, "sum"),
        "transaction_count": (price_col, "count"),
    }
    if sku_col and sku_col in work.columns:
        agg_spec["distinct_items"] = (sku_col, "nunique")
    else:
        agg_spec["distinct_items"] = (price_col, "count")

    grouped = (
        work.groupby(["_period", cat_col, city_col], as_index=False)
        .agg(**agg_spec)
        .sort_values(["_period", cat_col, city_col])
        .reset_index(drop=True)
    )

    grouped = grouped.rename(columns={cat_col: "category", city_col: "city", "_period": "observation_date"})
    grouped["month"] = pd.to_datetime(grouped["observation_date"]).dt.month
    grouped["seasonality"] = grouped["month"].apply(_assign_season_pk)

    grp = grouped.groupby(["category", "city"], sort=False)
    grouped["historical_price"] = grp["observed_median_market_price"].shift(1)
    grouped["average_competitor_price"] = grp["mean_observed_price"].shift(1)
    grouped["previous_period_sales"] = grp["units_sold"].shift(1)
    grouped["competitor_count"] = grp["distinct_items"].shift(1)

    grouped = grouped.dropna(
        subset=[
            "historical_price",
            "average_competitor_price",
            "previous_period_sales",
            "competitor_count",
            "observed_median_market_price",
        ]
    ).copy()

    grouped["price_spread_ratio"] = np.where(
        grouped["average_competitor_price"] > 0,
        grouped["historical_price"] / grouped["average_competitor_price"],
        1.0,
    )
    grouped["log_previous_sales"] = np.log1p(np.maximum(grouped["previous_period_sales"], 0.0))

    grouped["search_interest"] = np.nan
    grouped["product_cost"] = np.nan

    target_col = "observed_median_market_price"
    return grouped.reset_index(drop=True), target_col
