import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the generated dataset
df = pd.read_csv("listings_dataset.csv")

# 2. Separate Features (X) and Target (y)
feature_cols = [
    "latitude", "longitude", "area_sqm", "rooms", "is_renovated",
    "dist_city_center_km", "dist_metro_barekamutyun_km", "dist_university_ysu_km"
]
X = df[feature_cols]
y = df["price_amd"]

# 3. Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Create Scikit-Learn Pipeline
model_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
])

# 5. Train the Model
print("Training ML Fair-Price Estimator Model...")
model_pipeline.fit(X_train, y_train)

# 6. Evaluate Model Performance
y_pred = model_pipeline.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n--- Model Evaluation ---")
print(f"Mean Absolute Error (MAE): {mae:,.2f} AMD")
print(f"R² Score: {r2:.4f}")

# 7. Calculate Statistical Residuals & Standard Deviation for Outlier Flagging
residuals = y_test - y_pred
std_dev = np.std(residuals)

print(f"Residual Standard Deviation (σ): {std_dev:,.2f} AMD")

# 8. Save Trained Artifacts (Pipeline + Standard Deviation threshold)
model_payload = {
    "pipeline": model_pipeline,
    "feature_cols": feature_cols,
    "price_std_dev": std_dev
}

joblib.dump(model_payload, "fair_price_model.joblib")
print("\nModel pipeline saved successfully to 'fair_price_model.joblib'!")
