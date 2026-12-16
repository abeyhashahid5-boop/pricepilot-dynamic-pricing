"""
Tests for data cleaning and feature engineering.

A tiny hand-made table of orders is used here ONLY to check the logic of the
code (it is not training data).
"""
import numpy as np
import pandas as pd

import config
from data_cleaning import clean_orders
from feature_engineering import build_training_table


def raw_rows():
    rows = [
        # item_id, status, created_at, sku, price, qty, category
        (1, "complete", "1/5/2017", "SKU_A", 100, 1, "Men's Fashion"),
        (2, "complete", "1/20/2017", "SKU_A", 100, 1, "Men's Fashion"),
        (3, "received", "2/10/2017", "SKU_A", 110, 3, "Men's Fashion"),
        (4, "complete", "4/02/2017", "SKU_A", 90, 1, "Men's Fashion"),
        (5, "canceled", "4/03/2017", "SKU_A", 10, 1, "Men's Fashion"),      # canceled -> ignored
        (6, "complete", "3/01/2017", "SKU_B", 500, 1, "Superstore"),       # only one month
        (7, "complete", "5/01/2017", "SKU_C", 100, 1, "Computing"),
        (8, "complete", "6/01/2017", "SKU_C", 2500, 1, "Computing"),       # 25x jump -> data error
        (9, "complete", "6/01/2017", "SKU_D", 0, 1, "Computing"),          # zero price -> removed
        (10, "complete", "6/01/2017", "SKU_E", 300, 1, "\\N"),             # unknown category -> removed
    ]
    return pd.DataFrame(rows, columns=["item_id", "status", "created_at", "sku", "price",
                                       "qty_ordered", "category_name_1"])


def test_cleaning_keeps_only_valid_completed_orders():
    clean, report = clean_orders(raw_rows())
    assert set(clean["status"]) <= set(config.COMPLETED_STATUSES)
    assert (clean["price"] > 0).all()
    assert "SKU_E" not in set(clean["sku"])
    assert report["final_rows"] == 7          # rows 1, 2, 3, 4, 6, 7, 8


def test_reference_features_use_only_earlier_months():
    clean, _ = clean_orders(raw_rows())
    table, report = build_training_table(clean)

    # SKU_A appears in Jan, Feb and Apr -> two training rows (Feb and Apr)
    a = table[table["product_id"] == "SKU_A"].set_index("observation_month")
    assert list(a.index) == ["2017-02", "2017-04"]

    feb = a.loc["2017-02"]
    assert feb["ref_month"] == "2017-01" and feb["ref_gap_months"] == 1
    assert feb["ref_median_price"] == 100 and feb["observed_median_price"] == 110
    assert feb["prev_month_units"] == 2            # two units sold in January
    assert np.isclose(feb["log_price_change"], np.log(110 / 100))

    apr = a.loc["2017-04"]
    assert apr["ref_month"] == "2017-02" and apr["ref_gap_months"] == 2
    assert apr["prev_month_units"] == 0            # nothing sold in March

    # No row may use a reference from the same or a later month (no leakage)
    assert (table["ref_month"] < table["observation_month"]).all()

    # SKU_B has a single month (no reference); SKU_C's 25x jump is removed
    assert "SKU_B" not in set(table["product_id"])
    assert "SKU_C" not in set(table["product_id"])
    assert report["dropped_price_jumps_over_10x"] == 1


def test_chronological_split():
    from feature_engineering import assign_split
    assert assign_split("2017-12") == "train"
    assert assign_split("2018-01") == "validation"
    assert assign_split("2018-04") == "validation"
    assert assign_split("2018-05") == "test"
