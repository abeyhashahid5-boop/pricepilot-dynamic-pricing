from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def inspect_csv_columns(csv_path: str | Path, sample_rows: int = 5) -> Dict[str, object]:
    """Inspect real columns, dtypes, and sample rows without guessing schema."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    sample_df = pd.read_csv(path, nrows=sample_rows, low_memory=False)
    full_header = list(pd.read_csv(path, nrows=0).columns)
    return {
        "file_path": str(path),
        "column_count": len(full_header),
        "columns": full_header,
        "dtypes": sample_df.dtypes.astype(str).to_dict(),
        "sample_rows": sample_df.to_dict(orient="records"),
    }


def _find_first_matching_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for col in columns:
        col_l = col.lower()
        for cand in candidates:
            if cand.lower() in col_l:
                return col
    return None


def detect_schema_mapping(columns: List[str]) -> Dict[str, Optional[str]]:
    """Map real dataset columns to canonical internal names when present."""
    return {
        "date_col": _find_first_matching_column(
            columns, ["created_at", "order_date", "date", "invoice_date", "timestamp"]
        ),
        "price_col": _find_first_matching_column(
            columns, ["price", "unit_price", "selling_price", "item_price", "grand_total"]
        ),
        "qty_col": _find_first_matching_column(
            columns, ["qty_ordered", "quantity", "qty", "units_sold", "count"]
        ),
        "category_col": _find_first_matching_column(
            columns, ["category_name_1", "category", "main_category", "cat"]
        ),
        "sku_col": _find_first_matching_column(
            columns, ["sku", "item_id", "product_id", "id"]
        ),
        "name_col": _find_first_matching_column(
            columns, ["product_name", "name", "title", "item_name"]
        ),
        "status_col": _find_first_matching_column(
            columns, ["status", "order_status", "state"]
        ),
        "city_col": _find_first_matching_column(
            columns, ["city", "shipping_city", "region", "province"]
        ),
    }


def clean_ecommerce_data(
    csv_path: str | Path,
    max_rows: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """Load and clean raw Pakistani e-commerce transactions without fabricating values."""
    df = pd.read_csv(csv_path, nrows=max_rows, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    mapping = detect_schema_mapping(list(df.columns))

    price_col = mapping["price_col"]
    if not price_col:
        raise ValueError(
            f"Could not detect a price column automatically. Available columns: {list(df.columns)}"
        )

    status_col = mapping["status_col"]
    if status_col and status_col in df.columns:
        bad_statuses = {"cancel", "canceled", "cancelled", "refund", "refunded", "return", "returned", "fraud"}
        status_series = df[status_col].astype(str).str.strip().str.lower()
        df = df[~status_series.isin(bad_statuses)].copy()

    if df[price_col].dtype == object:
        cleaned_price = (
            df[price_col]
            .astype(str)
            .str.replace(r"[^\d.]", "", regex=True)
            .replace("", np.nan)
        )
        df[price_col] = pd.to_numeric(cleaned_price, errors="coerce")
    else:
        df[price_col] = pd.to_numeric(df[price_col], errors="coerce")

    df = df.dropna(subset=[price_col]).copy()
    df = df[df[price_col] > 0].copy()

    if len(df) > 100:
        low_q = df[price_col].quantile(0.005)
        high_q = df[price_col].quantile(0.995)
        df = df[(df[price_col] >= low_q) & (df[price_col] <= high_q)].copy()

    date_col = mapping["date_col"]
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).copy()
        df = df.sort_values(date_col).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    qty_col = mapping["qty_col"]
    if qty_col and qty_col in df.columns:
        df[qty_col] = pd.to_numeric(df[qty_col], errors="coerce").fillna(1.0)
        df[qty_col] = df[qty_col].clip(lower=1.0)
    else:
        qty_col = "_unit_count"
        df[qty_col] = 1.0
        mapping["qty_col"] = qty_col

    cat_col = mapping["category_col"]
    if cat_col and cat_col in df.columns:
        df[cat_col] = df[cat_col].astype(str).str.strip().replace({"": "Unknown", "nan": "Unknown"}).fillna("Unknown")
    else:
        cat_col = "_category"
        df[cat_col] = "General Retail"
        mapping["category_col"] = cat_col

    city_col = mapping["city_col"]
    if city_col and city_col in df.columns:
        df[city_col] = df[city_col].astype(str).str.strip().replace({"": "Pakistan", "nan": "Pakistan"}).fillna("Pakistan")
    else:
        city_col = "_city"
        df[city_col] = "Pakistan"
        mapping["city_col"] = city_col

    return df, mapping
