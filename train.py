"""
Step 5 - Training with systematic hyperparameter experiments.

Part A - output design (single output neuron, as in the brief):
  A  loss function   Huber vs MSE vs MAE
     Result: none of them beat simply repeating the last observed price, so the
     output layer was changed to predict a price RANGE (three quantiles).

Part B - tuning the final 3-output (quantile) network. Each stage changes ONE
kind of setting; the value with the lowest validation pinball loss is carried
into the next stage ("greedy" search):
  1 optimizer x learning rate   Adam vs SGD, 0.01 / 0.001 / 0.0001
  2 learning-rate schedule      with / without ReduceLROnPlateau
  3 L1 regularisation           0, 1e-5, 1e-4, 1e-3
  4 L2 regularisation           0, 1e-5, 1e-4, 1e-3
  5 dropout                     0, 0.1, 0.2, 0.3
  6 neuron configuration        64-32-16, 128-64-32, 256-128-64, 128-64
  7 batch size                  64, 256, 1024
  8 early stopping              on (patience 10) vs off (all 100 epochs)

Only the TRAIN months are used for fitting and only the VALIDATION months for
choosing settings. The TEST months are left untouched for evaluate.py.

Run:
    python train.py            # all experiments (about 10-15 minutes on a laptop CPU)
    python train.py --quick    # one run with the default settings (smoke test)
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

import config
from evaluate import price_report, quantile_report, save_figure
from model import build_model, compile_model
from preprocessing import (Preprocessor, load_training_table, make_feature_frame,
                           mask_sales_history, split_table)

BASE_CONFIG = {
    "output": "quantile",
    "loss": "pinball",
    "optimizer": "adam",
    "learning_rate": 1e-3,
    "hidden_units": [128, 64, 32],
    "dropout": 0.2,
    "l1": 0.0,
    "l2": 0.0,
    "batch_size": 256,
    "early_stopping": True,
    "patience": 10,
    "reduce_lr": False,
    "max_epochs": 100,
}

PART_A = ("A_single_output_loss", [{"output": "single", "loss": name} for name in ["huber", "mse", "mae"]])

PART_B = [
    ("1_optimizer_and_learning_rate",
     [{"optimizer": o, "learning_rate": lr} for o in ["adam", "sgd"] for lr in [1e-2, 1e-3, 1e-4]]),
    ("2_learning_rate_schedule", [{"reduce_lr": False}, {"reduce_lr": True}]),
    ("3_l1_regularization", [{"l1": v} for v in [0.0, 1e-5, 1e-4, 1e-3]]),
    ("4_l2_regularization", [{"l2": v} for v in [0.0, 1e-5, 1e-4, 1e-3]]),
    ("5_dropout", [{"dropout": v} for v in [0.0, 0.1, 0.2, 0.3]]),
    ("6_neuron_configuration", [{"hidden_units": u} for u in
                                [[64, 32, 16], [128, 64, 32], [256, 128, 64], [128, 64]]]),
    ("7_batch_size", [{"batch_size": b} for b in [64, 256, 1024]]),
    ("8_early_stopping", [{"early_stopping": True}, {"early_stopping": False}]),
]

SELECTION_METRIC = "pinball"   # validation pinball loss of the 3-output model, lower is better


def config_key(cfg):
    return json.dumps(cfg, sort_keys=True)


def describe(cfg):
    units = "-".join(str(u) for u in cfg["hidden_units"])
    return (f"{cfg['output']}/{cfg['loss']} {cfg['optimizer']} lr={cfg['learning_rate']:g} units={units} "
            f"drop={cfg['dropout']} l1={cfg['l1']:g} l2={cfg['l2']:g} bs={cfg['batch_size']} "
            f"es={'on' if cfg['early_stopping'] else 'off'} plateau={'on' if cfg['reduce_lr'] else 'off'}")


class ExperimentRunner:
    def __init__(self):
        table = load_training_table()
        self.train_df, self.val_df, _ = split_table(table)

        # Hide last month's sales for 30% of training rows (see config.SALES_MASK_RATE)
        train_features = mask_sales_history(make_feature_frame(self.train_df), config.SALES_MASK_RATE)
        self.preprocessor = Preprocessor().fit(train_features)
        self.x_train = self.preprocessor.transform(train_features)
        self.x_val = self.preprocessor.transform(make_feature_frame(self.val_df))
        self.y_train = self.train_df[config.TARGET_COLUMN].to_numpy(dtype="float32")
        self.y_val = self.val_df[config.TARGET_COLUMN].to_numpy(dtype="float32")

        # Baselines: "price stays the same" and a constant range from the training months
        self.constant_quantiles = np.quantile(self.y_train, config.QUANTILES)
        self.baseline_val = quantile_report(
            self.val_df["ref_median_price"], self.val_df["observed_median_price"],
            np.tile(self.constant_quantiles, (len(self.val_df), 1)))
        self.naive_val = price_report(self.val_df["ref_median_price"], self.val_df["observed_median_price"],
                                      np.zeros(len(self.val_df)))
        self.results, self.cache = [], {}
        self.best = None   # (score, run_id, cfg, history)
        config.HISTORIES_DIR.mkdir(parents=True, exist_ok=True)
        config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    def run(self, stage, cfg):
        key = config_key(cfg)
        if key in self.cache:                       # identical settings already trained
            row = dict(self.cache[key], stage=stage, reused_from=self.cache[key]["run_id"])
            self.results.append(row)
            return row

        run_id = f"run_{len(self.cache) + 1:02d}"
        keras.utils.set_random_seed(config.SEED)
        model = build_model(self.preprocessor.vocab_sizes(), len(self.preprocessor.numeric_features),
                            hidden_units=cfg["hidden_units"], dropout=cfg["dropout"],
                            l1=cfg["l1"], l2=cfg["l2"], output=cfg["output"])
        compile_model(model, cfg["optimizer"], cfg["learning_rate"], cfg["loss"])

        callbacks = []
        if cfg["early_stopping"]:
            callbacks.append(keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=cfg["patience"], restore_best_weights=True))
        if cfg["reduce_lr"]:
            callbacks.append(keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6))

        start = time.time()
        history = model.fit(self.x_train, self.y_train, validation_data=(self.x_val, self.y_val),
                            epochs=cfg["max_epochs"], batch_size=cfg["batch_size"],
                            callbacks=callbacks, verbose=0, shuffle=True)
        seconds = time.time() - start

        pred = model.predict(self.x_val, verbose=0, batch_size=4096)
        ref, actual = self.val_df["ref_median_price"], self.val_df["observed_median_price"]
        if cfg["output"] == "quantile":
            report = quantile_report(ref, actual, pred)
        else:                                           # single output: point metrics only
            report = price_report(ref, actual, pred.ravel())
        hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}

        row = {
            "run_id": run_id, "stage": stage, "settings": describe(cfg),
            **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in cfg.items()},
            "epochs_run": len(hist["loss"]), "best_epoch": int(np.argmin(hist["val_loss"])) + 1,
            "train_seconds": round(seconds, 1),
            "best_val_loss": round(min(hist["val_loss"]), 6),
            **{f"val_{k}": v for k, v in report.items() if k != "n"},
            "reused_from": "",
        }
        (config.HISTORIES_DIR / f"{run_id}.json").write_text(json.dumps(
            {"run_id": run_id, "config": cfg, "history": hist}, indent=1))
        self.cache[key] = row
        self.results.append(row)

        msg = f"  {run_id} [{stage}] {describe(cfg)} | epochs={len(hist['loss'])} "
        if cfg["output"] == "quantile":
            score = report[SELECTION_METRIC]
            if self.best is None or score < self.best[0]:
                model.save(config.MODEL_FILE)        # keep the best 3-output model found so far
                self.best = (score, run_id, dict(cfg), hist)
            msg += (f"val pinball={report['pinball']:.5f} coverage={report['coverage_80']:.3f} "
                    f"width={report['mean_range_width_percent']:.1f}% MAE=Rs {report['mae_pkr']:.2f}")
        else:
            msg += f"val MAE=Rs {report['mae_pkr']:.2f} RMSE=Rs {report['rmse_pkr']:.2f} (naive Rs {self.naive_val['mae_pkr']:.2f})"
        print(msg + f" ({seconds:.0f}s)", flush=True)
        return row

    def run_stage(self, stage, variants, current):
        print(f"\nStage {stage}")
        rows = [(self.run(stage, dict(current, **change)), dict(current, **change)) for change in variants]
        return rows

    def run_all(self, part_b, include_part_a=True):
        if include_part_a:
            self.run_stage(*PART_A, BASE_CONFIG)
        current = dict(BASE_CONFIG)
        for stage, variants in part_b:
            rows = self.run_stage(stage, variants, current)
            current = min(rows, key=lambda rc: rc[0][f"val_{SELECTION_METRIC}"])[1]
            print(f"  -> carried forward: {describe(current)}")
        return current


def save_outputs(runner, final_cfg):
    score, run_id, best_cfg, hist = runner.best
    runner.preprocessor.save(config.PREPROCESSOR_FILE)

    best_row = next(r for r in runner.results if r["run_id"] == run_id and not r.get("reused_from"))
    table = load_training_table()
    metadata = {
        "model_name": "PricePilot market-price MLP (quantile output)",
        "framework": f"TensorFlow {tf.__version__} / Keras {keras.__version__}",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "dataset": "Pakistan's Largest E-Commerce Dataset (Kaggle, zusmani), completed orders Jul 2016 - Aug 2018",
        "observation_unit": "one product (SKU) in one month",
        "target": "log(observed median price / reference price)",
        "outputs": {"quantiles": list(config.QUANTILES),
                    "meaning": "low (10th pct), typical (median) and high (90th pct) log price change"},
        "selected_run": run_id,
        "selection_metric": f"validation {SELECTION_METRIC} loss",
        "selected_config": best_cfg,
        "greedy_final_config": final_cfg,
        "numeric_features": runner.preprocessor.numeric_features,
        "categorical_features": runner.preprocessor.categorical_features,
        "rows": {s: int(n) for s, n in table["split"].value_counts().items()},
        "split_months": {
            "train": [runner.train_df["observation_month"].min(), runner.train_df["observation_month"].max()],
            "validation": [runner.val_df["observation_month"].min(), runner.val_df["observation_month"].max()],
        },
        "validation_metrics": {k.replace("val_", ""): v for k, v in best_row.items() if k.startswith("val_")},
        "validation_baseline_constant_range": runner.baseline_val,
        "validation_baseline_constant_quantiles": [float(v) for v in runner.constant_quantiles],
        "validation_naive_price_baseline": runner.naive_val,
        "sales_mask_rate": config.SALES_MASK_RATE,
    }
    config.MODEL_METADATA_FILE.write_text(json.dumps(metadata, indent=2))

    results = pd.DataFrame(runner.results)
    results.to_csv(config.EXPERIMENTS_FILE, index=False)
    plot_experiments(results, runner.baseline_val, hist, run_id)
    print(f"\nBest run: {run_id} -> {describe(best_cfg)}  (validation pinball {score:.5f})")
    print(f"Constant-range baseline on validation: pinball {runner.baseline_val['pinball']:.5f}")
    print(f"Saved model -> {config.MODEL_FILE}")
    print(f"Saved experiment table -> {config.EXPERIMENTS_FILE}")


def plot_experiments(results, baseline, best_hist, best_run_id):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8})

    unique = results[(results["reused_from"] == "") & (results["output"] == "quantile")].copy()
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(unique) + 1.3))
    labels = [f"{r.run_id}  {r.stage.split('_', 1)[1].replace('_', ' ')}: {r.optimizer} lr={r.learning_rate:g} "
              f"units={json.loads(r.hidden_units)} drop={r.dropout} l1={r.l1:g} l2={r.l2:g} bs={r.batch_size} "
              f"es={'on' if r.early_stopping else 'off'} plateau={'on' if r.reduce_lr else 'off'}"
              for r in unique.itertuples()]
    colors = ["#238a62" if r == best_run_id else "#9fb8ab" for r in unique["run_id"]]
    ax.barh(range(len(unique)), unique["val_pinball"], color=colors)
    ax.axvline(baseline["pinball"], color="#17241f", ls="--", lw=0.8, label="Baseline: same range for every product")
    ax.set_yticks(range(len(unique)), labels, fontsize=5.5)
    ax.invert_yaxis()
    lo = min(unique["val_pinball"].min(), baseline["pinball"])
    ax.set_xlim(lo * 0.97, max(unique["val_pinball"].max(), baseline["pinball"]) * 1.01)
    ax.set_xlabel("Validation pinball loss (lower is better)")
    ax.set_title("Hyperparameter experiments (dark green = selected model)")
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, "experiments_validation_pinball")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    epochs = np.arange(1, len(best_hist["loss"]) + 1)
    ax.plot(epochs, best_hist["loss"], label="Training loss", color="#a7afaa")
    ax.plot(epochs, best_hist["val_loss"], label="Validation loss", color="#238a62")
    ax.set(xlabel="Epoch", ylabel="Pinball loss", title=f"Learning curve of the selected model ({best_run_id})")
    ax.legend(frameon=False)
    save_figure(fig, "learning_curve_selected_model")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train the PricePilot MLP")
    parser.add_argument("--quick", action="store_true", help="single run with the default settings")
    args = parser.parse_args()

    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass
    runner = ExperimentRunner()
    print(f"Training rows: {len(runner.train_df):,} | validation rows: {len(runner.val_df):,}")
    print(f"Naive price baseline on validation: MAE Rs {runner.naive_val['mae_pkr']:.2f}")
    print(f"Constant-range baseline on validation: pinball {runner.baseline_val['pinball']:.5f}, "
          f"coverage {runner.baseline_val['coverage_80']:.3f}")

    if args.quick:
        final_cfg = runner.run_all([("0_quick_check", [{}])], include_part_a=False)
    else:
        final_cfg = runner.run_all(PART_B)
    save_outputs(runner, final_cfg)


if __name__ == "__main__":
    main()
