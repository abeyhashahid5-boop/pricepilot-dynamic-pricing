"""Tests for the shared preprocessing (training and prediction must encode alike)."""
import numpy as np
import pandas as pd

from preprocessing import Preprocessor, make_feature_frame, mask_sales_history


def sample_rows():
    return pd.DataFrame({
        "ref_median_price": [100.0, 2000.0, 50.0],
        "ref_min_price": [100.0, 1800.0, 50.0],
        "ref_max_price": [100.0, 2200.0, 50.0],
        "ref_order_count": [1, 4, 2],
        "ref_gap_months": [1, 3, 20],
        "prev_month_units": [2, np.nan, 0],
        "category_group": ["Clothing", "Electronics", "Clothing"],
        "month": [6, 11, 12],
    })


def test_feature_frame_values():
    f = make_feature_frame(sample_rows())
    assert f.loc[0, "ref_spread"] == 0.0
    assert np.isclose(f.loc[1, "ref_spread"], np.log(2200 / 1800))
    assert np.isclose(f.loc[1, "log_ref_count"], np.log1p(4))
    assert f.loc[2, "ref_gap_months"] == 12            # capped at 12 months
    assert f.loc[1, "prev_units_missing"] == 1.0       # unknown sales -> flag
    assert f.loc[1, "log_prev_units"] == 0.0
    assert f.loc[0, "prev_units_missing"] == 0.0


def test_masking_hides_sales():
    f = make_feature_frame(pd.concat([sample_rows()] * 200, ignore_index=True))
    masked = mask_sales_history(f, rate=0.5, seed=1)
    share = masked["prev_units_missing"].mean()
    assert 0.5 < share < 0.95                          # 1/3 were missing already, plus ~half of the rest


def test_transform_shapes_unknown_category_and_roundtrip(tmp_path):
    f = make_feature_frame(sample_rows())
    pre = Preprocessor().fit(f)
    x = pre.transform(f)
    assert x["numeric"].shape == (3, len(pre.numeric_features))
    assert x["category_group"].shape == (3, 1)
    assert x["category_group"].min() >= 1               # known categories never get id 0

    unseen = f.copy()
    unseen["category_group"] = "Never seen"
    assert (pre.transform(unseen)["category_group"] == 0).all()

    path = tmp_path / "pre.json"
    pre.save(path)
    loaded = Preprocessor.load(path)
    np.testing.assert_allclose(loaded.transform(f)["numeric"], x["numeric"])
