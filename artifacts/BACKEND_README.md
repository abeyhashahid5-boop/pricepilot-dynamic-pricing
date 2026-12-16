# PricePilot backend: trained neural network + FastAPI

The Python files in this repository are the backend of the PricePilot website. It:

1. cleans **Pakistan's Largest E-Commerce Dataset** (Kaggle) and builds a leakage-free training table,
2. trains a **TensorFlow/Keras MLP**, with the optimizer, learning-rate, regularisation, dropout, neuron, batch-size and early-stopping experiments from the project brief,
3. serves predictions through **FastAPI** (`POST /predict`). The endpoint accepts the same inputs as the website form,
4. shows the model's result on the website **without changing any frontend file**.

All results below come from real runs of this code. Nothing is estimated or invented.

---

## 1. Quick start (the model is already trained)

You need Python 3.12 or 3.13 (tested on 3.13) on Windows 64-bit, Linux or an Apple Silicon Mac. TensorFlow 2.22 has no build for Intel Macs.

```bash
cd pricepilot-dynamic-pricing      # the folder with index.html and config.py
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
uvicorn api.main:app --reload
```

Then open:

| Address | What you see |
|---|---|
| http://127.0.0.1:8000/ | Your PricePilot website with a new **Market-supported price** panel above "Episode decisions". Type a competitor price and the panel updates. |
| http://127.0.0.1:8000/docs | Interactive API page: open `POST /predict`, click **Try it out**, then **Execute**. |

The trained model is stored in `artifacts/`, so the dataset is not needed just to run the backend.

## 2. Repository layout

The website files and the backend files sit together in the repository's main folder:

```
pricepilot-dynamic-pricing/
├── index.html  app.js  styles.css  README.md  .github/      website (unchanged)
├── config.py  data_cleaning.py  feature_engineering.py ...  backend code
├── api/  artifacts/  frontend_connector/  data/  reports/  tests/
└── BACKEND_README.md                                        this file
```

(The code also works if all backend files are moved into a `backend` subfolder.)

GitHub Pages keeps publishing the same static website. GitHub Pages cannot run Python, so the backend runs on your computer (or on a Python host such as Hugging Face Spaces or Render).

## 3. How the website and the backend connect (frontend unchanged)

`app.js` runs everything in the browser and never calls a server. Since the frontend must not change:

1. The backend serves your `index.html`, `app.js` and `styles.css` exactly as they are on disk. Only website files are served; `.py` files and model files are never sent to the browser.
2. When the backend sends `index.html` to the browser, it adds one line to that response: `<script src="/backend-connector.js" defer></script>`. The file on disk is never edited.
3. `frontend_connector/pricepilot-backend.js` reads your form fields by their ids: `productName`, `productCategory`, `unitCost`, `labourSalary`, `availableStock`, `restockDays`, `marketing`, `competitorPrice` and `salesFile`. Whenever an input changes it calls `POST /predict` and draws the result panel with your existing CSS classes. The Q-learning simulator keeps working as before.

If you later want the GitHub Pages copy itself to use a deployed backend, `index.html` needs one extra line: `<script src="https://YOUR-BACKEND-ADDRESS/backend-connector.js" defer></script>`. That would be a frontend change, so it is not done here.

## 4. Rebuilding everything from the raw data

| Step | Command | What it produces |
|---|---|---|
| 0 | Download the dataset zip into `data/raw/` (see `data/raw/README.md`) | |
| 1 | `python data_cleaning.py` | `data/interim/clean_orders.csv.gz`, `reports/cleaning_report.json` |
| 2 | `python feature_engineering.py` | `data/processed/training_dataset.csv`, seasonal demand index in `artifacts/market_reference.json` |
| 3 | `python train.py` (about 10 min on a laptop CPU) | `artifacts/price_mlp.keras`, `artifacts/preprocessor.json`, `artifacts/model_metadata.json`, `reports/experiment_results.csv`, `reports/histories/`, figures |
| 4 | `python evaluate.py` | `reports/test_metrics.json`, figures |
| 5 | `pytest` | 20 automated tests |

`python train.py --quick` trains a single model in about 10 seconds, which is useful for checking your setup.

---

## 5. Method (for the report)

### 5.1 Data sources

| Source from the brief | Used? | Reason |
|---|---|---|
| A. Pakistan Largest E-commerce Dataset | **Yes** | 584,524 real order lines, Jul 2016 – Aug 2018, prices in PKR |
| B. Pakistan Bureau of Statistics (CPI) | No | The model works on price ratios relative to a current competitor price, so it never converts 2016-18 rupees into today's rupees |
| C. UCI Online Retail II | No | UK market in GBP; not equivalent to Pakistani data (the brief warns against merging) |
| D. Google Trends | No | No official API, and the brief notes that search interest is not purchasing demand |

Current market information comes from the shop owner: the competitor price typed into the form.

### 5.2 Cleaning (`data_cleaning.py`, counts from `reports/cleaning_report.json`)

| Step | Rows left |
|---|---|
| Raw file (including 464,051 blank Excel rows) | 1,048,575 |
| Blank rows removed | 584,524 |
| Only completed/delivered orders (`complete`, `closed`, `received`, `paid`, `cod`) | 315,487 |
| Product id present, price > 0, quantity > 0 | 314,645 |
| Category unknown (`\N`), so it cannot be matched to the website | 311,269 |

Result: 311,269 order lines and 63,794 products. Canceled, pending, fraud and refunded orders are excluded because they are not completed market transactions. `grand_total` and `discount_amount` are not used, because they match `price × quantity` in fewer than half of the rows.

### 5.3 Training table (`feature_engineering.py`)

**One row = one product (SKU) in one month.** The target is the median price the product actually sold at in that month. Features describe the product's most recent earlier month with sales, the "reference" month.

| Brief's feature | Column | How it is built | In the API it comes from |
|---|---|---|---|
| historical price / median market price | `ref_median_price` | median selling price in the reference month | median of the competitor price(s) |
| min / max market price | `ref_min_price`, `ref_max_price` | lowest / highest price that month | lowest / highest competitor price |
| competitor count | `ref_order_count` | number of price observations | number of competitor prices |
| previous-period sales | `prev_month_units` | units sold in the month before the target month | weekly sales from the uploaded file × 4.33 |
| seasonality / month | `month` | calendar month of the target month | current month in Pakistan |
| category | `category_group` | dataset category mapped to the website's 7 categories (table below) | the form's category |
| **target**: observed median market price | `observed_median_price` | median selling price in the target month | (predicted) |

Brand, city, stock availability, search interest, subcategory and product cost are not in the dataset, so they are not model inputs. Product cost is used only in the business rules (section 5.8).

**No leakage:** every feature comes from months *before* the target month. The scaling statistics are fitted on the training months only. The data is split by time, never shuffled across time:

| Split | Target months | Rows |
|---|---|---|
| Train | Aug 2016 – Dec 2017 | 28,253 |
| Validation (tuning) | Jan – Apr 2018 | 6,504 |
| Test (used once) | May – Aug 2018 | 6,010 |

Further rules: references older than 12 months are ignored. 18 rows with a price jump larger than 10× are treated as data errors and removed. Without a sales file the API treats sales as unknown, so 30% of training rows have their sales hidden on purpose: this teaches the network to predict in both cases.

Category mapping (judgement call): Men's/Women's Fashion → Clothing; Superstore, Soghaat → Food & Beverage; Beauty & Grooming → Beauty & Personal Care; Home & Living → Home & Living; Mobiles & Tablets, Computing, Appliances, Entertainment → Electronics; Health & Sports, Kids & Baby, Books, School & Education, Others → Other. The dataset has no Accessories category, so the API scores Accessories with the "Other" group and says so in its warnings.

### 5.4 What the network predicts, and why

* **Target in ratio form.** The network learns `log(price this month ÷ reference price)`. Prices in the data are from 2016-18, while shop owners type 2026 prices. Because the network only sees ratios, counts and categories (never an absolute rupee amount), inflation does not distort it. The rupee price is then `competitor price × e^(prediction)`.
* **Three outputs instead of one.** 77% of products kept exactly the same price from one month to the next. With a single output neuron (the brief's original design, kept as experiment A), every loss function failed to beat simply repeating the last price:

  | Single output, loss | Validation MAE (PKR) | "Repeat last price" |
  |---|---|---|
  | Huber | 78.84 | 66.42 |
  | MSE | 89.49 | 66.42 |
  | MAE | 66.47 (learned "no change") | 66.42 |

  The output layer was therefore changed (the brief allows architecture changes based on results). It now has **3 linear neurons** predicting the **10th, 50th and 90th percentile** of next month's price: a *low*, *typical* and *high* price. Training uses the pinball (quantile) loss. A small custom layer makes sure low ≤ typical ≤ high. The network can genuinely learn something here: how far prices tend to move for a given category, month and market situation.

### 5.5 Architecture (`model.py`)

```
category_group -> Embedding(4) --+
month          -> Embedding(3) --+--> Concatenate (12 values)
5 numeric features -------------+          |
                                    Dense 128, ReLU, L2 1e-5 -> Dropout 0.2
                                    Dense  64, ReLU, L2 1e-5 -> Dropout 0.2
                                    Dense  32, ReLU, L2 1e-5 -> Dropout 0.2
                                    Dense   3, linear -> OrderedQuantiles -> [low, typical, high]
```

Numeric features: price spread, log(number of observations), months since reference, log(last month's units), and a "sales unknown" flag.

### 5.6 Hyperparameter experiments (`train.py`, full table in `reports/experiment_results.csv`)

Greedy search: each stage changes one setting and carries forward the value with the lowest **validation pinball loss**. A fixed range for every product (from training data) scores **0.01667**.

| Stage | Values tried (validation pinball loss) | Kept |
|---|---|---|
| 1 Optimizer × learning rate | Adam 0.01: **0.01535**, Adam 0.001: 0.01551, Adam 0.0001: 0.01549, SGD 0.01: 0.01671, SGD 0.001: 0.01632, SGD 0.0001: 0.03768 (had not converged after 100 epochs) | Adam, 0.01 |
| 2 ReduceLROnPlateau | off: **0.01535**, on: 0.01535 (the rate was halved at epochs 16 and 20, but the best epoch was 11, which early stopping restored, so the results are identical) | off |
| 3 L1 | 0: **0.01535**, 1e-5: 0.01581, 1e-4: 0.01566, 1e-3: 0.01690 | 0 |
| 4 L2 | 0: 0.01535, 1e-5: **0.01532**, 1e-4: 0.01571, 1e-3: 0.01675 | 1e-5 |
| 5 Dropout | 0: 0.01550, 0.1: 0.01591, 0.2: **0.01532**, 0.3: 0.01538 | 0.2 |
| 6 Neurons | 64-32-16: 0.01558, 128-64-32: **0.01532**, 256-128-64: 0.01579, 128-64: 0.01537 | 128-64-32 |
| 7 Batch size | 64: 0.01551, 256: **0.01532**, 1024: 0.01545 | 256 |
| 8 Early stopping | on (patience 10): **0.01532**, off (100 epochs): 0.01558, and coverage fell from 84% to 59% (overfitting) | on |

**Selected model (run_14):** Adam, learning rate 0.01, 128-64-32 neurons, dropout 0.2, L2 1e-5, batch 256, early stopping. It stopped at epoch 26 and restored epoch 16. Validation pinball is 0.01532, which is 8% better than a fixed range.

### 5.7 Test results (May – Aug 2018, used once, `reports/test_metrics.json`)

| Metric | Trained MLP | Baseline |
|---|---|---|
| Typical price: MAE (PKR) | 115.03 | 114.72 (repeat last price) |
| Typical price: RMSE (PKR) | 769.55 | 770.07 |
| Typical price: R² | 0.99395 | 0.99394 |
| Range: pinball loss | **0.01891** | 0.01953 (same range for every product) |
| Range: share of real prices inside the 80% range | **84.0%** | 79.1% |
| Range: median width | 8.5% of price | 8.9% of price |

What this means, in plain words:

* **The typical price ties with "the price stays the same".** That is the honest finding: in this market, the best guess for next month's price is today's price. The R² of 0.994 mostly comes from the competitor price itself, not from the network.
* **The value of the network is the price range.** On months it never saw, its range was 3.2% more accurate than a fixed range, and it held 84% of real prices while usually being narrower. By category it was better for Food & Beverage (+12%), Other (+10%), Electronics (+6%) and Beauty (+1%), and slightly worse for Clothing (−0.4%) and Home & Living (−4%).
* **It learned real Pakistani sale seasons.** For one fresh competitor price, the low end of the range drops by 27–33% in **November** (White Friday) in every non-food category. In **May** (Ramadan/Eid sales in 2017-18) it drops by 24–29%, except Electronics at 14%. For Clothing it also drops in August (27%) and September (22%). Groceries stay within about 1%, except in May (5%). See `reports/figures/learned_price_drop_by_month.png`.
* Without a sales file the results barely change (pinball 0.01896, coverage 84.6%).

### 5.8 From the network's output to the recommended price (`prediction.py`)

1. **Effective unit cost** = unit cost + labour per unit. Labour per unit = monthly salary ÷ monthly units. Monthly units come from the uploaded sales history; without one, the frontend's own stock rule is used: stock × 7 ÷ restock days × 0.7 per week.
2. **Minimum viable price** = effective cost × 1.08. This is the 8% floor the frontend also uses.
3. **Market price** = competitor price × e^(typical output). **Range** = competitor price × e^(low) to e^(high), and never narrower than the competitor prices entered.
4. Recommendation:
   * market price ≥ minimum viable price → sell at the market price, status **Competitive**;
   * otherwise, if the minimum viable price is still inside the range → sell at the minimum viable price, status **Cost-constrained**;
   * otherwise → minimum viable price with a warning, status **Not competitive**.
5. Prices are rounded to Rs 10 steps above Rs 1,000 (Rs 5 above Rs 100). **Profit per unit** = recommended price − effective cost.
6. **No competitor price, no prediction:** the API returns `insufficient_market_data` and the minimum viable price, as the brief requires.

### 5.9 Demand level

Demand level is not a network output. It is a **seasonal demand index** computed from real orders: units sold per category group and calendar month in FY2016-17 and FY2017-18, each year divided by its own monthly average so that platform growth doesn't distort it. The 4 busiest months of each category are **High**, the 4 quietest are **Low**, and the rest are **Medium**.

### 5.10 Limitations (state these in the report)

* The data is from 2016-18 and from one online platform. Patterns may have shifted since then.
* Ramadan and Eid move about 11 days earlier each year. The "May" sale effect learned from 2017-18 really belongs to Ramadan/Eid, which in 2026-27 falls in February–March.
* The competitor price must be for the same or an equivalent product. One price is a thin basis, and the API warns about this.
* Marketing status and product name are not model inputs: the dataset has no marketing data, and its product names are mostly seller codes.

---

## 6. API reference

### Request: `POST /predict` (JSON)

| Field | Form field id | Required | Notes |
|---|---|---|---|
| `product_name` | `productName` | yes | 1–120 characters |
| `product_category` | `productCategory` | yes | one of the 7 dropdown options |
| `unit_cost` | `unitCost` | yes | PKR, > 0 |
| `labour_salary` | `labourSalary` | no (0) | monthly PKR |
| `available_stock` | `availableStock` | no (0) | units |
| `restock_days` | `restockDays` | no (14) | ≥ 1 |
| `marketing_active` | `marketing` | no | accepted, not used by the model |
| `competitor_price` | `competitorPrice` | **needed for a price** | PKR |
| `competitor_prices` | none | no | extra competitor prices (list) |
| `weekly_sales` | `salesFile` | no | average weekly units, computed by the connector with the same rule as `app.js` |
| `month` | none | no | 1–12, default: current month in Pakistan |

Invalid input (for example a negative cost or an unknown category) returns HTTP 422 with the reason.

### Example

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"product_name":"Summer Kurti","product_category":"Clothing","unit_cost":1500,
       "labour_salary":30000,"available_stock":20,"restock_days":14,
       "competitor_price":2800,"weekly_sales":12,"month":12}'
```

Real response (shortened):

```json
{
  "status": "ok",
  "product": "Summer Kurti",
  "predicted_market_price": 2800,
  "market_price_range": {"low": 2786, "high": 2812},
  "recommended_selling_price": 2800,
  "demand_level": "Medium",
  "profit_estimate": 722.63,
  "profit_margin_percent": 25.8,
  "estimated_monthly_profit": 37548.0,
  "market_status": "Competitive",
  "cost_breakdown": {"effective_unit_cost": 2077.37, "minimum_viable_price": 2243.56, "...": "..."},
  "explanation": "Using 1 competitor price (median Rs 2,800), the trained network expects ...",
  "warnings": ["Based on a single competitor price. ..."]
}
```

The same request for **November** returns a range of Rs 1,888 – 2,800 plus a "sale-season risk" warning.

Other endpoints: `GET /health`, `GET /model-info` (settings and metrics), `GET /categories`.

---

## 7. How to test every component

| Component | How to test | What you should see |
|---|---|---|
| Cleaning + feature engineering | `pytest tests/test_feature_engineering.py` | 3 tests pass: completed orders only, references only from earlier months, correct time split |
| Preprocessing | `pytest tests/test_preprocessing.py` | 3 tests pass: features, unknown category → id 0, save/load gives identical numbers |
| Trained model + business rules | `pytest tests/test_prediction.py` | 7 tests pass: price near the competitor price, low ≤ typical ≤ high, insufficient data without a competitor price, "Not competitive" when cost is too high, Accessories → Other |
| API | `pytest tests/test_api.py` | 7 tests pass: `/health`, `/model-info`, `/predict`, 422 for bad input, frontend served unchanged, backend files not exposed |
| Everything | `pytest` | `20 passed` |
| By hand: API | http://127.0.0.1:8000/docs → `POST /predict` → Try it out | JSON like the example above |
| By hand: website | http://127.0.0.1:8000/ → type 2800 as competitor price | the "Market-supported price" panel shows Rs 2,800 and a range |
| By hand: training | `python train.py --quick` | one run, prints its validation pinball loss |

## 8. Figures (`reports/figures/`, PNG and PDF at 300 dpi)

| File | What it shows |
|---|---|
| `experiments_validation_pinball` | One bar per experiment; shorter is better. The dashed line is the fixed-range baseline. The dark green bar is the chosen model. |
| `learning_curve_selected_model` | Training and validation loss per epoch. Validation loss stops improving after epoch 16, and early stopping keeps that version. |
| `test_predicted_vs_actual` | Each dot is one product-month in the test period. Dots on the dashed line are perfect predictions. |
| `test_range_quality_by_category` | For each category: grey = fixed range, green = trained network. Shorter is better. |
| `learned_price_drop_by_month` | How far below the competitor price the low end of the range goes, by category and month. Red cells are the sale months the network learned. |

## 9. Folder contents

```
pricepilot-dynamic-pricing/   (backend files only; website files not listed)
├── config.py               paths, rules and settings in one place
├── data_cleaning.py        step 1
├── feature_engineering.py  step 2
├── preprocessing.py        shared encoding for training and prediction
├── model.py                Keras MLP, quantile output layer, pinball loss
├── train.py                experiments and model selection
├── evaluate.py             one-time test evaluation and figures
├── prediction.py           prediction service with the business rules
├── api/main.py             FastAPI app (+ serves the unchanged frontend)
├── api/schemas.py          request/response formats
├── frontend_connector/     script that shows results on the website
├── artifacts/              trained model, preprocessor, metadata, demand index
├── data/processed/         training_dataset.csv (40,767 rows)
├── data/raw/               put the Kaggle file here (not in Git)
├── reports/                cleaning/feature reports, experiment table, test metrics, figures, histories
└── tests/                  20 automated tests
```
