"""
Step 6 - Evaluation on the held-out TEST months (May-Aug 2018).

The test set is used once, after all tuning decisions were made on the
validation months. Two questions are answered:

1. Price point ("typical" output): MAE, RMSE and R-squared in rupees,
   compared with the naive baseline "the price stays what it was".
2. Price range ("low" to "high" outputs): does the 80% range contain about
   80% of real prices, and is it better than giving every product the same
   fixed range? (pinball loss, coverage, average width)

Outputs:
    reports/test_metrics.json
    reports/figures/*.png and *.pdf (300 dpi)

Run:
    python evaluate.py
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------------------
# Metric helpers (also imported by train.py)
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred):
    """MAE, RMSE and R-squared."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }


def price_report(ref_price, true_price, predicted_log_change):
    """Point-prediction metrics in rupees (main) plus metrics on the log price change."""
    ref_price = np.asarray(ref_price, dtype=float)
    true_price = np.asarray(true_price, dtype=float)
    predicted_log_change = np.asarray(predicted_log_change, dtype=float)
    pred_price = ref_price * np.exp(predicted_log_change)
    pkr = regression_metrics(true_price, pred_price)
    change = regression_metrics(np.log(true_price / ref_price), predicted_log_change)
    ape = np.abs(pred_price - true_price) / true_price
    return {
        "mae_pkr": round(pkr["mae"], 2),
        "rmse_pkr": round(pkr["rmse"], 2),
        "r2_pkr": round(pkr["r2"], 5),
        "mape_percent": round(float(ape.mean() * 100), 3),
        "log_change_mae": round(change["mae"], 5),
        "log_change_rmse": round(change["rmse"], 5),
        "n": int(len(true_price)),
    }


def quantile_report(ref_price, true_price, predicted_quantiles):
    """Point metrics of the typical output + range metrics of low/high outputs."""
    pred = np.asarray(predicted_quantiles, dtype=float)
    actual = np.log(np.asarray(true_price, dtype=float) / np.asarray(ref_price, dtype=float))
    q = np.asarray(config.QUANTILES)
    error = actual.reshape(-1, 1) - pred
    pinball = float(np.mean(np.maximum(q * error, (q - 1) * error)))
    low, high = pred[:, 0], pred[:, -1]
    width = (np.exp(high) - np.exp(low)) * 100
    return {
        **price_report(ref_price, true_price, pred[:, 1]),
        "pinball": round(pinball, 6),
        "coverage_80": round(float(np.mean((actual >= low) & (actual <= high))), 4),
        "mean_range_width_percent": round(float(np.mean(width)), 2),
        "median_range_width_percent": round(float(np.median(width)), 2),
    }


def save_figure(fig, name):
    """Save every figure as both PNG and PDF at 300 dpi."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(config.FIGURES_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Test-set evaluation
# ---------------------------------------------------------------------------
def predict_quantiles(model, preprocessor, frame):
    from preprocessing import make_feature_frame
    inputs = preprocessor.transform(make_feature_frame(frame))
    return model.predict(inputs, verbose=0, batch_size=4096)


def fresh_competitor_rows(groups, months):
    """What the API sends for ONE fresh competitor price and no sales file."""
    rows = [{"ref_median_price": 1000.0, "ref_min_price": 1000.0, "ref_max_price": 1000.0,
             "ref_order_count": 1, "ref_gap_months": 1, "prev_month_units": np.nan,
             "category_group": g, "month": m} for g in groups for m in months]
    return pd.DataFrame(rows)


def main():
    import keras
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import model as _model_module  # noqa: F401  (registers the custom layer/loss for loading)
    from preprocessing import Preprocessor, load_training_table, split_table

    table = load_training_table()
    train, _, test = split_table(table)
    model = keras.models.load_model(config.MODEL_FILE, compile=False)
    preprocessor = Preprocessor.load(config.PREPROCESSOR_FILE)
    metadata = json.loads(config.MODEL_METADATA_FILE.read_text())

    ref, actual = test["ref_median_price"], test["observed_median_price"]
    pred = predict_quantiles(model, preprocessor, test)
    no_sales = test.copy()
    no_sales["prev_month_units"] = np.nan          # shop owner uploaded no sales file
    pred_no_sales = predict_quantiles(model, preprocessor, no_sales)
    constant = np.tile(metadata["validation_baseline_constant_quantiles"], (len(test), 1))

    results = {
        "test_months": [test["observation_month"].min(), test["observation_month"].max()],
        "mlp": quantile_report(ref, actual, pred),
        "mlp_without_sales_history": quantile_report(ref, actual, pred_no_sales),
        "baseline_constant_range": quantile_report(ref, actual, constant),
        "naive_baseline_repeat_reference_price": price_report(ref, actual, np.zeros(len(test))),
    }
    per_group = {}
    for group, idx in test.groupby("category_group").groups.items():
        rows = test.loc[idx]
        per_group[group] = {
            "mlp": quantile_report(rows["ref_median_price"], rows["observed_median_price"], pred[idx]),
            "baseline_constant_range": quantile_report(rows["ref_median_price"], rows["observed_median_price"],
                                                       constant[idx]),
        }
    results["per_category_group"] = per_group
    config.TEST_METRICS_FILE.write_text(json.dumps(results, indent=2))

    # ---- Figures -----------------------------------------------------------
    plt.rcParams.update({"font.size": 9})

    # 1. Typical prediction vs actual price (log scales: prices run from Rs 10 to Rs 300,000)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(actual, ref * np.exp(pred[:, 1]), s=4, alpha=0.3, color="#238a62", edgecolors="none")
    lims = [actual.min() * 0.8, actual.max() * 1.2]
    ax.plot(lims, lims, color="#17241f", lw=0.8, ls="--", label="Perfect prediction")
    ax.set(xscale="log", yscale="log", xlim=lims, ylim=lims,
           xlabel="Actual median price (PKR, log scale)", ylabel="Predicted typical price (PKR, log scale)",
           title="Test months May-Aug 2018: predicted vs actual")
    ax.legend(frameon=False, loc="upper left")
    save_figure(fig, "test_predicted_vs_actual")
    plt.close(fig)

    # 2. Range quality by category: model vs one fixed range for everything
    groups = sorted(per_group)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(groups))
    ax.bar(x - 0.2, [per_group[g]["baseline_constant_range"]["pinball"] for g in groups], 0.4,
           label="Same range for every product", color="#a7afaa")
    ax.bar(x + 0.2, [per_group[g]["mlp"]["pinball"] for g in groups], 0.4, label="Trained MLP", color="#238a62")
    ax.set_xticks(x, groups, rotation=20, ha="right")
    ax.set_ylabel("Pinball loss (lower is better)")
    ax.set_title("Test months: quality of the predicted price range by category")
    ax.legend(frameon=False)
    save_figure(fig, "test_range_quality_by_category")
    plt.close(fig)

    # 3. What the model learned: how far prices can drop, by category and month
    group_names = sorted(train["category_group"].unique())
    months = list(range(1, 13))
    grid = predict_quantiles(model, preprocessor, fresh_competitor_rows(group_names, months))
    low_pct = ((np.exp(grid[:, 0]) - 1) * 100).reshape(len(group_names), len(months))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    image = ax.imshow(low_pct, cmap="RdYlGn", vmin=-30, vmax=0, aspect="auto")
    ax.set_xticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(len(group_names)), group_names)
    for i in range(len(group_names)):
        for j in range(12):
            ax.text(j, i, f"{low_pct[i, j]:.0f}%", ha="center", va="center", fontsize=6.5)
    fig.colorbar(image, ax=ax, label="Low end of range vs. competitor price")
    ax.set_title("Learned downside risk: low end of the 80% range for one fresh competitor price")
    save_figure(fig, "learned_price_drop_by_month")
    plt.close(fig)

    summary = {k: v for k, v in results.items() if k != "per_category_group"}
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {config.TEST_METRICS_FILE} and figures in {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
