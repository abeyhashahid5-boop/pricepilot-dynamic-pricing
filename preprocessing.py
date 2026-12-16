from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES: List[str] = [
    "historical_price",
    "average_competitor_price",
    "competitor_count",
    "previous_period_sales",
    "price_spread_ratio",
    "log_previous_sales",
    "month",
]

CATEGORICAL_FEATURES: List[str] = [
    "category",
    "city",
    "seasonality",
]


@dataclass
class PreparedSplits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: List[str]
    split_dates: Dict[str, str]


def chronological_split(
    df: pd.DataFrame,
    target_col: str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Split dataset chronologically without shuffling future into past."""
    ordered = df.sort_values("observation_date").reset_index(drop=True)
    n = len(ordered)
    if n < 20:
        raise ValueError(f"Not enough aggregated observations ({n}) to form train/val/test splits.")

    train_end = max(1, int(n * train_frac))
    val_end = max(train_end + 1, int(n * (train_frac + val_frac)))
    val_end = min(val_end, n - 1)

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()

    split_dates = {
        "train_start": str(pd.to_datetime(train_df["observation_date"]).min().date()),
        "train_end": str(pd.to_datetime(train_df["observation_date"]).max().date()),
        "val_start": str(pd.to_datetime(val_df["observation_date"]).min().date()),
        "val_end": str(pd.to_datetime(val_df["observation_date"]).max().date()),
        "test_start": str(pd.to_datetime(test_df["observation_date"]).min().date()),
        "test_end": str(pd.to_datetime(test_df["observation_date"]).max().date()),
    }
    return train_df, val_df, test_df, split_dates


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def prepare_model_matrices(
    df: pd.DataFrame,
    target_col: str,
) -> PreparedSplits:
    train_df, val_df, test_df, split_dates = chronological_split(df, target_col=target_col)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]).astype(np.float32)
    X_val = preprocessor.transform(val_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]).astype(np.float32)
    X_test = preprocessor.transform(test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]).astype(np.float32)

    y_train = train_df[target_col].to_numpy(dtype=np.float32)
    y_val = val_df[target_col].to_numpy(dtype=np.float32)
    y_test = test_df[target_col].to_numpy(dtype=np.float32)

    feature_names = list(preprocessor.get_feature_names_out())

    return PreparedSplits(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        preprocessor=preprocessor,
        feature_names=feature_names,
        split_dates=split_dates,
    )


def save_preprocessor(preprocessor: ColumnTransformer, path: str) -> None:
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str) -> ColumnTransformer:
    return joblib.load(path)
