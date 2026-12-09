# Yerevan Rental Housing Market Fair-Price Estimator

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://appapppy-5idnczyhduawfcpw5p8rqc.streamlit.app/)

**Live Interactive Demo:** [https://appapppy-5idnczyhduawfcpw5p8rqc.streamlit.app/](https://appapppy-5idnczyhduawfcpw5p8rqc.streamlit.app/)

An end-to-end Machine Learning valuation and anomaly-detection pipeline for Yerevan residential rentals. The system ingests apartment listings into SQLite, computes geodesic distances to key municipal landmarks, benchmarks regression models in log-currency space, and serves real-time valuations with proportional +/- 2 sigma fraud/overpricing alerts via FastAPI and Streamlit.

## Architecture Overview

```text
scraper_cron.py --> listings.db (SQLite) --> train_model.py --> fair_price_model.joblib
                                                 |                    |
                                                 v                    v
                                        model_metadata.json     app.py (FastAPI) &
                                                                streamlit_app.py (UI)
```

## Model Benchmark & Holdout Evaluation
Trained on **1,500** active Yerevan listings (`log(price_amd)` target):

| Model | 5-Fold CV Log-MAE | 5-Fold CV Log-RMSE | 5-Fold CV R2 |
| :--- | :---: | :---: | :---: |
| Ridge Regression | 0.0912 | 0.1147 | 0.9463 |
| Random Forest | 0.0878 | 0.1125 | 0.9485 |
| Gradient Boosting | 0.0718 | 0.0906 | 0.9665 |
| HistGradient Boosting | 0.0732 | 0.0941 | 0.9639 |

* **Selected Production Model:** `Gradient Boosting`
* **Holdout MAE:** `47,190.92 AMD`
* **Holdout RMSE:** `66,773.77 AMD`
* **Holdout R2:** `0.9540`
* **Log Residual Sigma:** `0.0957` (`+/- 2 sigma` bounds flag predatory overpricing or suspiciously underpriced scam listings)

## Quickstart

```bash
pip install -r requirements.txt
python scraper_cron.py
python train_model.py
pytest -v
uvicorn app:app --reload
streamlit run streamlit_app.py
```

## Project Structure
* `notebooks/01_eda_and_modeling.ipynb` - Exploratory analysis, Yerevan district visualizations, and CV evaluation.
* `features.py` - Shared Yerevan coordinates and geodesic distance calculations.
* `generate_data.py` & `scraper_cron.py` - Yerevan listing synthesis and SQLite (`listings.db`) ingestion.
* `train_model.py` - 5-fold cross-validation benchmark and model/metadata export.
* `app.py` - FastAPI REST service (`/health`, `/api/v1/model-info`, `/api/v1/valuation`).
* `streamlit_app.py` - Interactive map-based valuation and fraud-check web UI.
* `tests/test_api.py` - Pytest integration suite.
