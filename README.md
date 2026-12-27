# FMCG Sales Forecasting (ML + Deep Learning)

M.Tech AI & Data Science project by Manthan Kewlani.

Forecasts weekly sales 1–12 weeks ahead for **1,400 store × category series** (140 stores × 10 categories), comparing a seasonal baseline, LightGBM and deep learning models, with a Streamlit dashboard for the results.

![Dashboard overview](docs/dashboard_screenshots/page1_executive_overview.png)

## Models compared
Seasonal naive, LightGBM, LSTM, PatchTST, STL-DCSInformer-ETS (base paper), MSTL-TFT-ETS (proposed; ran as a TFT in execution), a residual-corrected hybrid, and ensembles of these.

## Results
Models were selected on validation data only (fold 3, weeks 114–125, the same 108,371 rows for every model).

| Model | Role | Validation result (fold 3) |
|---|---|---|
| **C4a** (PatchTST + LightGBM-median blend) | Selected for store × category weekly forecasts | WAPE 0.4028, MAE 2.918, RMSE 3.786, MASE 0.779, bias −0.042 |
| **M2-L1** (LightGBM-median) | Comparison model | RMSE 3.7755, bias −0.0062 |
| **D3** | Rejected under the pre-set selection rules | WAPE 0.4027 |

For aggregated store / category / chain planning, the **ENS21** ensemble is recommended: WAPE 0.4176, bias +0.0006 on test set B. That test set was reused across several phases, so it is not independent evidence.

## Dashboard
| Store × category | Demand classification |
|---|---|
| ![Store x category](docs/dashboard_screenshots/page4_store_x_category.png) | ![Demand classification](docs/dashboard_screenshots/page7_demand_classification.png) |

## What is where
| Location | Contents |
|---|---|
| `src/` | Data preparation, features, models, evaluation and analysis code |
| `notebooks/` | Executed phase notebooks and one complete notebook, with outputs |
| `notebooks/individual_models/` | 17 notebooks, one per model or model variant |
| `app/` | Streamlit dashboard and forecast/verification scripts |
| `dashboard/` | Earlier version of the dashboard |
| `configs/` | Project configuration |
| `results/` | Final comparison tables |
| `tests/` | Unit tests |
| `docs/dashboard_screenshots/` | Dashboard images |
| [Releases](../../releases): `dataset.zip` | The 14 raw CSV files |
| [Releases](../../releases): `trained_models.zip` | Trained model weights (`.pt`) and LightGBM models (`.txt`) |

**Not included:** intermediate and processed data, saved forecasts (`outputs/`), reports, thesis and Power BI files.

### Model notebooks
| Notebook | Model | Status |
|---|---|---|
| [M1](notebooks/individual_models/Model_01_M1.ipynb) | Seasonal naive | reference |
| [M2](notebooks/individual_models/Model_02_M2.ipynb) | LightGBM (Tweedie) | superseded |
| [M3](notebooks/individual_models/Model_03_M3.ipynb) | LSTM seq2seq | not selected |
| [M4](notebooks/individual_models/Model_04_M4.ipynb) | PatchTST | benchmark |
| [M5](notebooks/individual_models/Model_05_M5.ipynb) | STL-DCSInformer-ETS (base paper) | rejected |
| [M6](notebooks/individual_models/Model_06_M6.ipynb) | MSTL-TFT-ETS (proposed; ran as TFT) | not selected |
| [M7](notebooks/individual_models/Model_07_M7.ipynb) | M6 + LightGBM residual correction | not selected |
| [M2-P19](notebooks/individual_models/Model_08_M2-P19.ipynb) | LightGBM Tweedie, tuned (lr 0.02, 31 leaves) | not selected |
| [M3-P19](notebooks/individual_models/Model_09_M3-P19.ipynb) | LSTM, learning rate 1e-4 | not selected |
| [ENS19](notebooks/individual_models/Model_10_ENS19.ipynb) | Ensemble M4+M3+M2 (Phase 19 weights) | not selected |
| [ENS19-EQ](notebooks/individual_models/Model_11_ENS19-EQ.ipynb) | Equal-weight ensemble M4+M3+M2 (reference) | reference |
| [M2-L1](notebooks/individual_models/Model_12_M2-L1.ipynb) | LightGBM-median (L1 objective) | component of C4a |
| [ENS21](notebooks/individual_models/Model_13_ENS21.ipynb) | Ensemble PatchTST + LightGBM-median (Phase 21 weights) | general-purpose benchmark |
| [ENS21-REC](notebooks/individual_models/Model_14_ENS21-REC.ipynb) | ENS21 + WLS-variance reconciliation | rejected |
| [M4-REC](notebooks/individual_models/Model_15_M4-REC.ipynb) | PatchTST + WLS-variance reconciliation | rejected |
| [C4a](notebooks/individual_models/Model_16_C4a.ipynb) | LightGBM-median (+PatchTST weight 0-0.10) x volume-tercile scaling | SELECTED (store x category weekly WAPE) |
| [D3](notebooks/individual_models/Model_17_D3.ipynb) | Volume-tercile PatchTST weights + tercile scaling | rejected |

### Dataset files
The dataset was provided for the project; its origin is unverified.

| File | Contents |
|---|---|
| `ORDER.csv`, `ORDER_ITEM.csv` | Orders and the items in each order |
| `PRODUCT.csv`, `CATEGORY.csv` | Products and their categories |
| `STORE.csv`, `CHANNEL.csv` | Stores and sales channels |
| `CUSTOMER.csv` | Customer IDs, city, state, segment and status |
| `PRICE_CHANGE.csv`, `PROMOTION.csv` | Weekly price changes and promotions |
| `EXTERNAL_FACTOR.csv` | Holidays, temperature, rainfall, trend and CPI by store and week |
| `CAMPAIGN_TOUCH.csv`, `MARKETING_CHANNEL.csv` | Marketing contacts and channels |
| `SESSION.csv` | Customer sessions |
| `SUPPORT_TICKET.csv` | Support tickets |

### Using the dataset and models
Extract `dataset.zip` so the CSV files are in `data/raw/`, and `trained_models.zip` so the model folders are in `models/`. The dashboard and forecast scripts also need the saved files in `outputs/`, which are not published, so they will not run from this repository alone.

## Setup
Python 3.13:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Tech stack
Python, pandas, LightGBM, PyTorch, NeuralForecast, statsmodels, SHAP, Streamlit
