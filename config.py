"""
Central settings for the PricePilot backend.

Every other module imports its paths and constants from here, so a change
(for example the chronological split dates) only has to be made once.
"""
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Folder layout
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"              # put the Kaggle zip/CSV here (not committed to Git)
INTERIM_DIR = DATA_DIR / "interim"      # cleaned order lines (generated, not committed)
PROCESSED_DIR = DATA_DIR / "processed"  # model-training CSV (committed)
ARTIFACTS_DIR = BASE_DIR / "artifacts"  # trained model + preprocessing files (committed)
REPORTS_DIR = BASE_DIR / "reports"      # experiment tables, metrics, figures (committed)
FIGURES_DIR = REPORTS_DIR / "figures"

# The frontend (index.html, app.js, styles.css) is either in the same folder
# as these backend files (everything in the repository's main folder) or one
# folder above (backend placed in a "backend" subfolder). Both layouts work.
FRONTEND_DIR = BASE_DIR if (BASE_DIR / "index.html").exists() else BASE_DIR.parent

CLEAN_ORDERS_FILE = INTERIM_DIR / "clean_orders.csv.gz"
CLEANING_REPORT_FILE = REPORTS_DIR / "cleaning_report.json"
TRAINING_DATA_FILE = PROCESSED_DIR / "training_dataset.csv"
FEATURE_REPORT_FILE = REPORTS_DIR / "feature_engineering_report.json"

MODEL_FILE = ARTIFACTS_DIR / "price_mlp.keras"
PREPROCESSOR_FILE = ARTIFACTS_DIR / "preprocessor.json"
MARKET_REFERENCE_FILE = ARTIFACTS_DIR / "market_reference.json"
MODEL_METADATA_FILE = ARTIFACTS_DIR / "model_metadata.json"

EXPERIMENTS_FILE = REPORTS_DIR / "experiment_results.csv"
HISTORIES_DIR = REPORTS_DIR / "histories"
TEST_METRICS_FILE = REPORTS_DIR / "test_metrics.json"

# File names that data_cleaning.py looks for inside data/raw/
RAW_FILE_CANDIDATES = [
    "Pakistan Largest Ecommerce Dataset.csv",
    "archive_2.zip",
    "archive.zip",
    "pakistans-largest-ecommerce-dataset.zip",
]

# ---------------------------------------------------------------------------
# Data cleaning rules
# ---------------------------------------------------------------------------
# Only order lines that were actually completed or delivered count as an
# observed market transaction. In the raw data the company itself labels
# these statuses "Net" or "Valid" in the BI Status column. Canceled,
# pending, fraud and refunded orders are excluded.
COMPLETED_STATUSES = ["complete", "closed", "received", "paid", "cod"]

# The raw columns the pipeline really uses (all exist in the Kaggle file).
RAW_COLUMNS = ["item_id", "status", "created_at", "sku", "price",
               "qty_ordered", "category_name_1"]

# ---------------------------------------------------------------------------
# Category mapping: dataset categories -> the 7 categories in the frontend
# ---------------------------------------------------------------------------
# The frontend dropdown offers: Clothing, Food & Beverage, Beauty & Personal
# Care, Home & Living, Electronics, Accessories, Other. The model is trained
# on these groups so that what the shop owner selects matches what the model
# learned. (The mapping is a documented judgement call, see README.)
DATASET_TO_GROUP = {
    "Men's Fashion": "Clothing",
    "Women's Fashion": "Clothing",
    "Superstore": "Food & Beverage",
    "Soghaat": "Food & Beverage",
    "Beauty & Grooming": "Beauty & Personal Care",
    "Home & Living": "Home & Living",
    "Mobiles & Tablets": "Electronics",
    "Computing": "Electronics",
    "Appliances": "Electronics",
    "Entertainment": "Electronics",
    "Health & Sports": "Other",
    "Kids & Baby": "Other",
    "Books": "Other",
    "School & Education": "Other",
    "Others": "Other",
}

FRONTEND_CATEGORIES = [
    "Clothing", "Food & Beverage", "Beauty & Personal Care", "Home & Living",
    "Electronics", "Accessories", "Other",
]

# The dataset has no separate "Accessories" category, so the model has never
# seen that group. Requests for Accessories are scored with the "Other" group
# and the API says so in its warnings.
FRONTEND_TO_MODEL_GROUP = {c: c for c in FRONTEND_CATEGORIES}
FRONTEND_TO_MODEL_GROUP["Accessories"] = "Other"

# ---------------------------------------------------------------------------
# Feature engineering rules
# ---------------------------------------------------------------------------
MAX_GAP_MONTHS = 12                  # ignore reference prices older than a year
MAX_ABS_LOG_CHANGE = float(np.log(10))  # >10x jumps are treated as data errors

# Chronological split on the TARGET month (no shuffling across time).
TRAIN_END_MONTH = "2017-12"   # Aug 2016 - Dec 2017 -> train
VALID_END_MONTH = "2018-04"   # Jan 2018 - Apr 2018 -> validation
                              # May 2018 - Aug 2018 -> test

# Seasonal demand index is computed from two complete fiscal years.
DEMAND_INDEX_FISCAL_YEARS = [("2016-07", "2017-06"), ("2017-07", "2018-06")]

# ---------------------------------------------------------------------------
# Modelling settings
# ---------------------------------------------------------------------------
SEED = 42
# The absolute price level is deliberately NOT a model input. Training prices
# are from 2016-18 while shop owners type 2026 prices; using only ratios and
# counts keeps the model valid despite years of inflation.
NUMERIC_FEATURES = [
    "ref_spread",           # log(max / min) price in the reference month
    "log_ref_count",        # log(1 + number of price observations)
    "ref_gap_months",       # months between the reference month and target month
    "log_prev_units",       # log(1 + units sold in the previous calendar month)
    "prev_units_missing",   # 1 if sales history is unknown, else 0
]
CATEGORICAL_FEATURES = ["category_group", "month"]
TARGET_COLUMN = "log_price_change"      # log(observed price / reference price)
PRICE_TARGET_COLUMN = "observed_median_price"
REFERENCE_PRICE_COLUMN = "ref_median_price"

# Share of training rows whose sales history is hidden on purpose, so that
# the network also learns to predict for shops that upload no sales file.
SALES_MASK_RATE = 0.3

# The network predicts three quantiles of next month's price change:
# low (10th percentile), typical (median) and high (90th percentile).
# Low-to-high is therefore an 80% market price range.
QUANTILES = (0.10, 0.50, 0.90)

# ---------------------------------------------------------------------------
# Business rules used by the API
# ---------------------------------------------------------------------------
MIN_MARGIN = 0.08        # never recommend below effective cost + 8% (same floor as the frontend)
WEEKS_PER_MONTH = 4.33   # same conversion the frontend uses
