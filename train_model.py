import json
import sqlite3
import datetime
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from features import NUMERIC_FEATURES, CATEGORICAL_FEATURES, FEATURE_COLS, add_geospatial_features

DB_NAME = "listings.db"


def load_training_data() -> pd.DataFrame:
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql("SELECT * FROM web_listings WHERE is_active = 1", conn)
    conn.close()
    if len(df) < 50:
        raise RuntimeError("Insufficient active records in listings.db. Run scraper_cron.py first.")
    return add_geospatial_features(df)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def main():
    df = load_training_data()
    print(f"Loaded {len(df)} active listings from '{DB_NAME}'.")

    X = df[FEATURE_COLS]
    y_amd = df["price_amd"].values
    y_log = np.log(y_amd)

    X_train, X_test, y_train_log, y_test_log, y_train_amd, y_test_amd = train_test_split(
        X, y_log, y_amd, test_size=0.20, random_state=42
    )

    candidates = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42),
        "HistGradient Boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=42),
    }

    benchmark_results = {}
    best_name = None
    best_cv_mae = float("inf")
    best_pipeline = None

    print("\n--- 5-Fold Cross-Validation Benchmark (Log-Target Scale) ---")
    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("regressor", estimator),
        ])
        cv = cross_validate(
            pipe,
            X_train,
            y_train_log,
            cv=5,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=-1,
        )
        cv_mae = float(-cv["test_mae"].mean())
        cv_rmse = float(-cv["test_rmse"].mean())
        cv_r2 = float(cv["test_r2"].mean())

        benchmark_results[name] = {
            "cv_log_mae": round(cv_mae, 4),
            "cv_log_rmse": round(cv_rmse, 4),
            "cv_r2": round(cv_r2, 4),
        }
        print(f"{name:22s} | CV Log-MAE: {cv_mae:.4f} | CV Log-RMSE: {cv_rmse:.4f} | CV R²: {cv_r2:.4f}")

        if cv_mae < best_cv_mae:
            best_cv_mae = cv_mae
            best_name = name
            best_pipeline = pipe

    print(f"\nSelected Best Model: {best_name}")
    best_pipeline.fit(X_train, y_train_log)

    # Evaluate in real AMD currency on the held-out test set
    y_pred_log = best_pipeline.predict(X_test)
    y_pred_amd = np.exp(y_pred_log)

    test_mae_amd = float(mean_absolute_error(y_test_amd, y_pred_amd))
    test_rmse_amd = float(root_mean_squared_error(y_test_amd, y_pred_amd))
    test_r2_amd = float(r2_score(y_test_amd, y_pred_amd))

    # Proportional residual standard deviation in log space
    log_residuals = y_test_log - y_pred_log
    sigma_log = float(np.std(log_residuals))

    print("\n--- Holdout Test Evaluation (AMD Currency) ---")
    print(f"Test MAE:  {test_mae_amd:,.2f} AMD")
    print(f"Test RMSE: {test_rmse_amd:,.2f} AMD")
    print(f"Test R²:   {test_r2_amd:.4f}")
    print(f"Residual Log-Sigma (σ_log): {sigma_log:.4f} (~±{sigma_log * 100:.1f}% 1σ band)")

    joblib.dump(
        {
            "pipeline": best_pipeline,
            "feature_cols": FEATURE_COLS,
            "sigma_log": sigma_log,
            "best_model_name": best_name,
        },
        "fair_price_model.joblib",
    )

    metadata = {
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "dataset_rows": int(len(df)),
        "selected_model": best_name,
        "test_metrics_amd": {
            "mae_amd": round(test_mae_amd, 2),
            "rmse_amd": round(test_rmse_amd, 2),
            "r2": round(test_r2_amd, 4),
            "sigma_log": round(sigma_log, 4),
        },
        "cv_benchmark": benchmark_results,
    }
    with open("model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved 'fair_price_model.joblib' and 'model_metadata.json' successfully!")


if __name__ == "__main__":
    main()
