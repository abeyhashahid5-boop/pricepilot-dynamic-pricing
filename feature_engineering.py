"""
Step 2 - Feature engineering.

Turns cleaned order lines into the model-training table. Each row is ONE
product (SKU) in ONE target month, with:

  * the target: the median price the product actually sold at that month
    (observed_median_price), and
  * features that were known BEFORE that month: the product's latest earlier
    observed market price (the "reference" price), how spread out those
    prices were, how many observations there were, how long ago that was,
    last month's units sold, the calendar month and the category group.

No feature uses information from the target month itself, which keeps the
dataset free of future-data leakage.

It also builds the seasonal demand index used for the API's demand level.

Run:
    python feature_engineering.py
"""
import json

import numpy as np
import pandas as pd

import config


def load_clean_orders(path=config.CLEAN_ORDERS_FILE):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python data_cleaning.py` first.")
    return pd.read_csv(path, parse_dates=["order_date"])


def month_index(period_series):
    """Convert monthly periods to consecutive integers (Jan 2017 - Dec 2016 = 1)."""
    return period_series.dt.year * 12 + period_series.dt.month


def build_product_month_table(orders):
    """Aggregate order lines to one row per product per month."""
    orders = orders.copy()
    orders["year_month"] = orders["order_date"].dt.to_period("M")
    grouped = orders.groupby(["sku", "year_month"], sort=False)
    table = grouped.agg(
        observed_median_price=("price", "median"),
        min_price=("price", "min"),
        max_price=("price", "max"),
        order_count=("price", "size"),
        units_sold=("qty_ordered", "sum"),
    ).reset_index()

    # A handful of SKUs are filed under more than one category; keep the most
    # frequent category of that product in that month.
    category = (orders.groupby(["sku", "year_month", "category"], sort=False).size()
                .rename("n").reset_index()
                .sort_values(["sku", "year_month", "n"], ascending=[True, True, False])
                .drop_duplicates(["sku", "year_month"]))
    table = table.merge(category[["sku", "year_month", "category"]], on=["sku", "year_month"])
    table["category_group"] = table["category"].map(config.DATASET_TO_GROUP)
    return table


def add_reference_features(table):
    """Attach the product's most recent EARLIER month as the reference."""
    table = table.sort_values(["sku", "year_month"]).reset_index(drop=True)
    table["month_idx"] = month_index(table["year_month"])
    previous = table.groupby("sku", sort=False)
    table["ref_month"] = previous["year_month"].shift(1)
    table["ref_month_idx"] = previous["month_idx"].shift(1)
    table["ref_median_price"] = previous["observed_median_price"].shift(1)
    table["ref_min_price"] = previous["min_price"].shift(1)
    table["ref_max_price"] = previous["max_price"].shift(1)
    table["ref_order_count"] = previous["order_count"].shift(1)
    table["ref_units_sold"] = previous["units_sold"].shift(1)
    table["ref_gap_months"] = table["month_idx"] - table["ref_month_idx"]
    # Units sold in the calendar month just before the target month
    # (zero when the product had no sales that month).
    table["prev_month_units"] = np.where(table["ref_gap_months"] == 1, table["ref_units_sold"], 0.0)
    return table


def assign_split(observation_month):
    if observation_month <= config.TRAIN_END_MONTH:
        return "train"
    if observation_month <= config.VALID_END_MONTH:
        return "validation"
    return "test"


def build_training_table(orders):
    report = {}
    table = add_reference_features(build_product_month_table(orders))
    report["product_months_total"] = int(len(table))

    table = table[table["ref_median_price"].notna()].copy()
    report["product_months_with_earlier_price"] = int(len(table))

    table = table[table["ref_gap_months"] <= config.MAX_GAP_MONTHS]
    report[f"after_reference_gap_le_{config.MAX_GAP_MONTHS}_months"] = int(len(table))

    table["log_price_change"] = np.log(table["observed_median_price"] / table["ref_median_price"])
    too_large = table["log_price_change"].abs() > config.MAX_ABS_LOG_CHANGE
    report["dropped_price_jumps_over_10x"] = int(too_large.sum())
    table = table[~too_large].copy()

    table["observation_month"] = table["year_month"].astype(str)
    table["ref_month"] = table["ref_month"].astype(str)
    table["month"] = table["year_month"].dt.month.astype(int)
    table["split"] = table["observation_month"].map(assign_split)

    columns = [
        "sku", "category", "category_group", "observation_month", "month", "split",
        "ref_month", "ref_gap_months", "ref_median_price", "ref_min_price",
        "ref_max_price", "ref_order_count", "prev_month_units",
        "observed_median_price", "log_price_change",
    ]
    table = table[columns].rename(columns={"sku": "product_id"})
    table["ref_gap_months"] = table["ref_gap_months"].astype(int)
    table["ref_order_count"] = table["ref_order_count"].astype(int)
    table = table.sort_values(["observation_month", "product_id"]).reset_index(drop=True)

    report["final_rows"] = int(len(table))
    report["unique_products"] = int(table["product_id"].nunique())
    report["rows_per_split"] = {k: int(v) for k, v in table["split"].value_counts().items()}
    report["months_per_split"] = {
        s: [table.loc[table["split"] == s, "observation_month"].min(),
            table.loc[table["split"] == s, "observation_month"].max()]
        for s in ["train", "validation", "test"]
    }
    report["rows_per_category_group"] = {k: int(v) for k, v in table["category_group"].value_counts().items()}
    report["share_price_unchanged"] = round(float((table["log_price_change"].abs() < 0.005).mean()), 4)
    return table, report


def build_seasonal_demand_index(orders):
    """
    Seasonal demand index per category group and calendar month.

    For each complete fiscal year, units sold in a month are divided by that
    group's average monthly units in the same fiscal year (this removes the
    platform's growth between years). The two years are then averaged.
    1.00 = an average month, 1.30 = 30% busier than average.
    Months are labelled High / Medium / Low by ranking the 12 months of each
    group into thirds.
    """
    orders = orders.copy()
    orders["year_month"] = orders["order_date"].dt.to_period("M")
    yearly_indices = []
    for start, end in config.DEMAND_INDEX_FISCAL_YEARS:
        window = orders[(orders["year_month"] >= pd.Period(start, "M")) &
                        (orders["year_month"] <= pd.Period(end, "M"))]
        units = window.groupby(["category_group", "year_month"])["qty_ordered"].sum().reset_index()
        units["month"] = units["year_month"].dt.month
        units["index"] = units["qty_ordered"] / units.groupby("category_group")["qty_ordered"].transform("mean")
        yearly_indices.append(units[["category_group", "month", "index"]])
    combined = pd.concat(yearly_indices).groupby(["category_group", "month"])["index"].mean().reset_index()

    result = {}
    for group, rows in combined.groupby("category_group"):
        rows = rows.sort_values("index").reset_index(drop=True)
        levels = {}
        for rank, row in rows.iterrows():
            level = "Low" if rank < 4 else ("Medium" if rank < 8 else "High")
            levels[str(int(row["month"]))] = {"index": round(float(row["index"]), 3), "level": level}
        result[group] = levels
    return result


def main():
    orders = load_clean_orders()
    print(f"Loaded {len(orders):,} cleaned order lines")

    table, report = build_training_table(orders)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TRAINING_DATA_FILE, index=False)

    demand_index = build_seasonal_demand_index(orders)
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    reference = {
        "seasonal_demand_index": demand_index,
        "demand_index_source": "Units sold per category group and calendar month, "
                               "Pakistan e-commerce orders FY2016-17 and FY2017-18 "
                               "(completed/delivered orders only).",
    }
    existing = {}
    if config.MARKET_REFERENCE_FILE.exists():
        existing = json.loads(config.MARKET_REFERENCE_FILE.read_text())
    existing.update(reference)
    config.MARKET_REFERENCE_FILE.write_text(json.dumps(existing, indent=2))

    config.FEATURE_REPORT_FILE.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved training table -> {config.TRAINING_DATA_FILE}")
    print(f"Saved seasonal demand index -> {config.MARKET_REFERENCE_FILE}")


if __name__ == "__main__":
    main()
