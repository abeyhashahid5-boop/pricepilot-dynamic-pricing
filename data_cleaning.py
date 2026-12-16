"""
Step 1 - Data cleaning.

Reads the raw "Pakistan's Largest E-Commerce Dataset" (Kaggle, Zeeshan-ul-hassan
Usmani) and keeps only order lines that can be trusted as real market
transactions. Every removal is counted and written to
reports/cleaning_report.json so the cleaning can be explained in the report.

Run:
    python data_cleaning.py                 # looks inside data/raw/
    python data_cleaning.py path/to/file    # or give the CSV / zip path
"""
import json
import sys
from pathlib import Path

import pandas as pd

import config


def find_raw_file(explicit_path=None):
    """Return the path of the raw dataset (CSV or the Kaggle zip)."""
    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"Raw data file not found: {path}")
        return path
    for name in config.RAW_FILE_CANDIDATES:
        candidate = config.RAW_DIR / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Raw dataset not found. Download it from "
        "https://www.kaggle.com/datasets/zusmani/pakistans-largest-ecommerce-dataset "
        f"and place the zip or CSV in {config.RAW_DIR}"
    )


def load_raw(path):
    """Load only the columns the pipeline uses. pandas reads zip files directly."""
    df = pd.read_csv(path, usecols=config.RAW_COLUMNS, low_memory=False)
    return df


def clean_orders(df):
    """Apply the cleaning rules and return (clean_df, report_dict)."""
    report = {"raw_rows_including_blank": int(len(df))}

    # 1. The Excel export contains ~464k completely blank rows at the bottom.
    df = df.dropna(how="all")
    report["after_dropping_blank_rows"] = int(len(df))

    # 2. Tidy text columns.
    df = df.copy()
    df["status"] = df["status"].astype("string").str.strip().str.lower()
    df["sku"] = df["sku"].astype("string").str.strip()
    df["category_name_1"] = df["category_name_1"].astype("string").str.strip()

    # 3. Keep completed / delivered orders only.
    df = df[df["status"].isin(config.COMPLETED_STATUSES)]
    report["after_keeping_completed_statuses"] = int(len(df))
    report["completed_statuses_used"] = config.COMPLETED_STATUSES

    # 4. A price observation needs a product id, a positive price and a quantity.
    df = df[df["sku"].notna() & (df["sku"] != "")]
    df = df[(df["price"] > 0) & (df["qty_ordered"] > 0)]
    report["after_valid_sku_price_qty"] = int(len(df))

    # 5. Dates are stored as month/day/year text.
    df["order_date"] = pd.to_datetime(df["created_at"], format="%m/%d/%Y", errors="coerce")
    report["unparseable_dates_dropped"] = int(df["order_date"].isna().sum())
    df = df[df["order_date"].notna()]

    # 6. Category "\N" or empty means unknown. Those rows cannot be mapped to a
    #    frontend category, so they are dropped.
    known = df["category_name_1"].isin(list(config.DATASET_TO_GROUP.keys()))
    report["unknown_category_rows_dropped"] = int((~known).sum())
    df = df[known]

    # 7. Each order line should appear once.
    before = len(df)
    df = df.drop_duplicates(subset=["item_id"])
    report["duplicate_item_ids_dropped"] = int(before - len(df))

    df = df.rename(columns={"category_name_1": "category"})
    df["category_group"] = df["category"].map(config.DATASET_TO_GROUP)
    df = df[["item_id", "order_date", "sku", "category", "category_group",
             "price", "qty_ordered", "status"]].sort_values(["order_date", "item_id"])

    report["final_rows"] = int(len(df))
    report["unique_products"] = int(df["sku"].nunique())
    report["date_range"] = [str(df["order_date"].min().date()), str(df["order_date"].max().date())]
    report["rows_per_category_group"] = {k: int(v) for k, v in df["category_group"].value_counts().items()}
    return df.reset_index(drop=True), report


def main(explicit_path=None):
    raw_path = find_raw_file(explicit_path)
    print(f"Reading raw data from: {raw_path}")
    raw = load_raw(raw_path)
    clean, report = clean_orders(raw)
    report["source_file"] = raw_path.name

    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(config.CLEAN_ORDERS_FILE, index=False, compression="gzip")
    config.CLEANING_REPORT_FILE.write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print(f"Saved cleaned order lines -> {config.CLEAN_ORDERS_FILE}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
