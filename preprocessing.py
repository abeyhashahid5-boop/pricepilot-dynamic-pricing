"""
Step 3 - Preprocessing shared by training AND prediction.

The same functions turn a training row or an API request into model inputs,
so the numbers the model sees in production are encoded exactly as they were
during training. The fitted settings (means, standard deviations and category
vocabularies) are saved to artifacts/preprocessor.json.
"""
import json

import numpy as np
import pandas as pd

import config

BINARY_FEATURES = {"prev_units_missing"}   # left as 0/1, not standardised


def make_feature_frame(df):
    """
    Compute the model features from the raw columns.

    Expected columns: ref_median_price, ref_min_price, ref_max_price,
    ref_order_count, ref_gap_months, prev_month_units (may be NaN = unknown),
    category_group, month.
    """
    out = pd.DataFrame(index=df.index)
    ref_min = df["ref_min_price"].astype(float)
    ref_max = df["ref_max_price"].astype(float)

    out["ref_spread"] = np.log(ref_max / ref_min)
    out["log_ref_count"] = np.log1p(df["ref_order_count"].astype(float))
    out["ref_gap_months"] = df["ref_gap_months"].astype(float).clip(1, config.MAX_GAP_MONTHS)

    units = pd.to_numeric(df["prev_month_units"], errors="coerce")
    out["prev_units_missing"] = units.isna().astype(float)
    out["log_prev_units"] = np.log1p(units.fillna(0.0).clip(lower=0))

    out["category_group"] = df["category_group"].astype(str)
    out["month"] = df["month"].astype(int).astype(str)
    return out


def mask_sales_history(feature_frame, rate, seed=config.SEED):
    """Hide last month's sales for a random share of rows (training only)."""
    masked = feature_frame.copy()
    rng = np.random.default_rng(seed)
    hide = rng.random(len(masked)) < rate
    masked.loc[hide, "log_prev_units"] = 0.0
    masked.loc[hide, "prev_units_missing"] = 1.0
    return masked


class Preprocessor:
    """Standardises numeric features and maps categories to integer ids."""

    def __init__(self, numeric_features=None, categorical_features=None):
        self.numeric_features = list(numeric_features or config.NUMERIC_FEATURES)
        self.categorical_features = list(categorical_features or config.CATEGORICAL_FEATURES)
        self.means, self.stds, self.vocab = {}, {}, {}

    # -- fitting ---------------------------------------------------------
    def fit(self, feature_frame):
        for col in self.numeric_features:
            if col in BINARY_FEATURES:
                self.means[col], self.stds[col] = 0.0, 1.0
                continue
            mean = float(feature_frame[col].mean())
            std = float(feature_frame[col].std())
            self.means[col] = mean
            self.stds[col] = std if std > 1e-8 else 1.0
        for col in self.categorical_features:
            # id 0 is reserved for values never seen in training ("unknown")
            values = sorted(feature_frame[col].astype(str).unique())
            self.vocab[col] = {value: i + 1 for i, value in enumerate(values)}
        return self

    # -- transforming ----------------------------------------------------
    def transform(self, feature_frame):
        numeric = np.column_stack([
            (feature_frame[col].to_numpy(dtype=float) - self.means[col]) / self.stds[col]
            for col in self.numeric_features
        ]).astype("float32")
        inputs = {"numeric": numeric}
        for col in self.categorical_features:
            mapping = self.vocab[col]
            ids = feature_frame[col].astype(str).map(lambda v: mapping.get(v, 0))
            inputs[col] = ids.to_numpy(dtype="int32").reshape(-1, 1)
        return inputs

    def vocab_sizes(self):
        """Embedding input sizes (+1 for the unknown id 0)."""
        return {col: len(v) + 1 for col, v in self.vocab.items()}

    # -- saving / loading ------------------------------------------------
    def to_dict(self):
        return {
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "means": self.means,
            "stds": self.stds,
            "vocab": self.vocab,
        }

    def save(self, path=config.PREPROCESSOR_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path=config.PREPROCESSOR_FILE):
        data = json.loads(path.read_text())
        obj = cls(data["numeric_features"], data["categorical_features"])
        obj.means, obj.stds, obj.vocab = data["means"], data["stds"], data["vocab"]
        return obj


def load_training_table(path=config.TRAINING_DATA_FILE):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python feature_engineering.py` first.")
    return pd.read_csv(path)


def split_table(table):
    return (table[table["split"] == "train"].reset_index(drop=True),
            table[table["split"] == "validation"].reset_index(drop=True),
            table[table["split"] == "test"].reset_index(drop=True))
