# FMCG Sales Forecasting (ML + Deep Learning)

M.Tech AI & Data Science project by Vaibhavi Parmar.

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

## Repository structure
| Folder | Contents |
|---|---|
| `src/` | Data preparation, features, models, evaluation and analysis |
| `notebooks/` | Executed notebooks with outputs, one per phase plus a complete one |
| `app/` | Streamlit dashboard and forecast/verification scripts |
| `dashboard/` | Earlier version of the dashboard |
| `configs/` | Project configuration |
| `results/` | Final comparison tables |
| `tests/` | Unit tests |

## Data and trained models
The dataset (origin unverified), trained models and saved forecasts are not in this repository because of their size. The dashboard, the forecast scripts and some tests need those files, so they will not run from this repository alone. The notebooks can be read here with their saved outputs.

## Setup
Python 3.13:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Tech stack
Python, pandas, LightGBM, PyTorch, NeuralForecast, statsmodels, SHAP, Streamlit
