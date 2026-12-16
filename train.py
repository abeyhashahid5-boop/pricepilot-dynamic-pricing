from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import tensorflow as tf
from tensorflow import keras

from data_cleaning import clean_ecommerce_data, inspect_csv_columns
from evaluate import compute_regression_metrics
from feature_engineering import build_market_dataset
from model import build_mlp_model
from preprocessing import prepare_model_matrices, save_preprocessor


def get_experiment_configs() -> List[Dict[str, Any]]:
    """Required hyperparameter & regularization experiments for semester evaluation."""
    return [
        {"name": "baseline_adam_lr1e-3", "optimizer": "adam", "lr": 1e-3, "batch_size": 32, "units": [128, 64, 32], "dropout": 0.2, "l1": 1e-5, "l2": 1e-4, "use_plateau": True},
        {"name": "optimizer_sgd_lr1e-2", "optimizer": "sgd", "lr": 1e-2, "batch_size": 32, "units": [128, 64, 32], "dropout": 0.2, "l1": 1e-5, "l2": 1e-4, "use_plateau": True},
        {"name": "optimizer_sgd_lr1e-3", "optimizer": "sgd", "lr": 1e-3, "batch_size": 32, "units": [128, 64, 32], "dropout": 0.2, "l1": 1e-5, "l2": 1e-4, "use_plateau": True},
        {"name": "lr_0.01_adam", "optimizer": "adam", "lr": 1e-2, "batch_size": 32, "units": [128, 64, 32], "dropout": 0.2, "l1": 1e-5, "l2": 1e-4, "use_plateau": True},
        {"name": "lr_0.0001_adam", "optimizer": "adam", "lr": 1e-4, "batch_size": 32, "units": [128, 64, 32], "dropout": 0.2, "l1": 1e-5, "l2": 1e-4, "use_plateau": True},
        {"name": "no_lr_scheduler", "optimizer": "adam", "lr": 1e-3, "batch_size": 32, "units": [128, 64, 32], "dropout": 0.2, "l1": 1e-5, "l2": 1e-4, "use_plateau": False},
        {"name": "high_l1_reg", "optimizer": "adam", "lr": 1e-3, "batch_size": 32, "units": [128, 64, 32], "dropout": 0.2, "l1": 1e-3, "l2": 1e-4, "use_plateau": True},
        {"name": "high_l2_reg", "optimizer": "adam", "lr": 1e-3, "batch_size": 32, "units": [128, 64, 32], "dropout": 0.2, "l1": 1e-5, "l2": 1e-2, "use_plateau": True},
        {"name": "higher_dropout_0.4", "optimizer": "adam", "lr": 1e-3, "batch_size": 32, "units": [128, 64, 32], "dropout": 0.4, "l1": 1e-5, "l2": 1e-4, "use_plateau": True},
        {"name": "neurons_64_32_16", "optimizer": "adam", "lr": 1e-3, "batch_size": 32, "units": [64, 32, 16], "dropout": 0.2, "l1": 1e-5, "l2": 1e-4, "use_plateau": True},
        {"name": "neurons_256_128_64", "optimizer": "adam", "lr": 1e-3, "batch_size": 32, "units": [256, 128, 64], "dropout": 0.2, "l1": 1e-5, "l2": 1e-4, "use_plateau": True},
        {"name": "batch_size_16", "optimizer": "adam", "lr": 1e-3, "batch_size": 16, "units": [128, 64, 32], "dropout": 0.2, "l1": 1e-5, "l2": 1e-4, "use_plateau": True},
        {"name": "batch_size_64", "optimizer": "adam", "lr": 1e-3, "batch_size": 64, "units": [128, 64, 32], "dropout": 0.2, "l1": 1e-5, "l2": 1e-4, "use_plateau": True},
    ]


def run_training(
    csv_path: str,
    artifacts_dir: str = "artifacts",
    epochs: int = 40,
    max_rows: int | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    np.random.seed(seed)
    tf.random.set_seed(seed)

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inspection = inspect_csv_columns(csv_path)
    print(f"Detected {inspection['column_count']} columns in {csv_path}: {inspection['columns']}")

    cleaned_df, mapping = clean_ecommerce_data(csv_path, max_rows=max_rows)
    market_df, target_col = build_market_dataset(cleaned_df, mapping=mapping, freq="W")
    market_df.to_csv(out_dir / "engineered_market_dataset.csv", index=False)

    splits = prepare_model_matrices(market_df, target_col=target_col)
    save_preprocessor(splits.preprocessor, str(out_dir / "preprocessor.joblib"))

    results: List[Dict[str, Any]] = []
    best_val_mae = float("inf")
    best_model: keras.Model | None = None
    best_config_name = ""

    for cfg in get_experiment_configs():
        model = build_mlp_model(
            input_dim=splits.X_train.shape[1],
            hidden_units=cfg["units"],
            dropout_rate=cfg["dropout"],
            l1_reg=cfg["l1"],
            l2_reg=cfg["l2"],
            optimizer_name=cfg["optimizer"],
            learning_rate=cfg["lr"],
        )

        callbacks: List[keras.callbacks.Callback] = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=6,
                restore_best_weights=True,
            )
        ]
        if cfg["use_plateau"]:
            callbacks.append(
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=3,
                    min_lr=1e-6,
                )
            )

        history = model.fit(
            splits.X_train,
            splits.y_train,
            validation_data=(splits.X_val, splits.y_val),
            epochs=epochs,
            batch_size=cfg["batch_size"],
            callbacks=callbacks,
            verbose=0,
        )

        val_preds = model.predict(splits.X_val, verbose=0).reshape(-1)
        val_metrics = compute_regression_metrics(splits.y_val, val_preds)

        record = {
            "experiment": cfg["name"],
            "config": cfg,
            "epochs_ran": len(history.history.get("loss", [])),
            "val_metrics": val_metrics,
        }
        results.append(record)
        print(f"[{cfg['name']}] val_metrics={val_metrics}")

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_model = model
            best_config_name = cfg["name"]

    assert best_model is not None
    best_model_path = out_dir / "best_model.keras"
    best_model.save(best_model_path)

    test_preds = best_model.predict(splits.X_test, verbose=0).reshape(-1)
    test_metrics = compute_regression_metrics(splits.y_test, test_preds)

    summary = {
        "rows_engineered": len(market_df),
        "feature_count": len(splits.feature_names),
        "split_dates": splits.split_dates,
        "best_experiment": best_config_name,
        "best_val_mae": best_val_mae,
        "test_metrics": test_metrics,
        "experiments": results,
    }

    with open(out_dir / "experiments.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Best model ({best_config_name}) saved to {best_model_path}. Test metrics: {test_metrics}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PricePilot MLP pricing model.")
    parser.add_argument("--csv", required=True, help="Path to Pakistan Largest Ecommerce Dataset.csv")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Directory to save model & artifacts")
    parser.add_argument("--epochs", type=int, default=40, help="Max epochs per experiment")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row limit for quick smoke tests")
    args = parser.parse_args()

    run_training(
        csv_path=args.csv,
        artifacts_dir=args.artifacts_dir,
        epochs=args.epochs,
        max_rows=args.max_rows,
    )
