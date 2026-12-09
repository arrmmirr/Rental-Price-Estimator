import json
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from features import FEATURE_COLS, add_geospatial_features

# 1. Load Trained Artifacts & Metadata
try:
    model_payload = joblib.load("fair_price_model.joblib")
    pipeline = model_payload["pipeline"]
    sigma_log = model_payload["sigma_log"]
    best_model_name = model_payload.get("best_model_name", "Regressor")
except Exception as e:
    raise RuntimeError(
        "Model file 'fair_price_model.joblib' not found or outdated. Run 'python train_model.py' first!"
    ) from e


class ValuationRequest(BaseModel):
    latitude: float = Field(..., ge=40.10, le=40.25, description="Yerevan latitude (40.10 to 40.25)")
    longitude: float = Field(..., ge=44.40, le=44.60, description="Yerevan longitude (44.40 to 44.60)")
    area_sqm: float = Field(..., gt=10, le=500, description="Apartment area in square meters")
    rooms: int = Field(..., ge=1, le=10, description="Number of rooms")
    floor: int = Field(2, ge=1, le=30, description="Apartment floor")
    total_floors: int = Field(5, ge=1, le=30, description="Total floors in the building")
    building_type: Literal["monolith", "stone", "panel"] = Field("stone", description="Building construction type")
    is_renovated: Literal[0, 1] = Field(1, description="1 if renovated, 0 otherwise")
    actual_price_amd: float | None = Field(None, gt=0, description="Optional asking rent in AMD to check for anomalies")


app = FastAPI(
    title="Algorithmic Rental Housing Market Fair-Price Estimator",
    description="Yerevan real estate valuation engine with geospatial features and proportional ±2σ anomaly detection.",
    version="2.0.0",
)


@app.get("/")
def read_root():
    return {"message": "Fair-Price Estimator API is active.", "model": best_model_name}


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": True, "selected_model": best_model_name}


@app.get("/api/v1/model-info")
def get_model_info():
    try:
        with open("model_metadata.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"selected_model": best_model_name, "sigma_log": sigma_log}


@app.post("/api/v1/valuation")
def estimate_valuation(request: ValuationRequest):
    # Assemble 1-row DataFrame so column names match the fitted ColumnTransformer
    raw_df = pd.DataFrame([{
        "latitude": request.latitude,
        "longitude": request.longitude,
        "area_sqm": request.area_sqm,
        "rooms": request.rooms,
        "floor": min(request.floor, request.total_floors),
        "total_floors": request.total_floors,
        "building_type": request.building_type,
        "is_renovated": request.is_renovated,
    }])

    enriched_df = add_geospatial_features(raw_df)[FEATURE_COLS]

    # Predict in log-AMD space and exponentiate back to AMD
    pred_log = float(pipeline.predict(enriched_df)[0])
    estimated_price = float(np.exp(pred_log))

    # Proportional ±1σ (fair market range) and ±2σ (anomaly threshold) bounds
    lower_1std = float(np.exp(pred_log - sigma_log))
    upper_1std = float(np.exp(pred_log + sigma_log))
    lower_2std = float(np.exp(pred_log - 2 * sigma_log))
    upper_2std = float(np.exp(pred_log + 2 * sigma_log))

    assessment = "Fair Market Price Range"
    risk_flags = []

    if request.actual_price_amd is not None:
        price_diff = request.actual_price_amd - estimated_price
        pct_diff = (price_diff / estimated_price) * 100

        if request.actual_price_amd > upper_2std:
            assessment = "Predatory Pricing Risk (Overpriced)"
            risk_flags.append(
                f"Listed price exceeds fair value by > +2σ (+{price_diff:,.0f} AMD / +{pct_diff:.1f}%)"
            )
        elif request.actual_price_amd < lower_2std:
            assessment = "Rental Fraud / Scam Risk (Suspiciously Underpriced)"
            risk_flags.append(
                f"Listed price is below fair value by > -2σ ({price_diff:,.0f} AMD / {pct_diff:.1f}%)"
            )

    return {
        "coordinates": {"latitude": request.latitude, "longitude": request.longitude},
        "distances_km": {
            "city_center": float(enriched_df["dist_city_center_km"].iloc[0]),
            "metro_barekamutyun": float(enriched_df["dist_metro_barekamutyun_km"].iloc[0]),
            "university_ysu": float(enriched_df["dist_university_ysu_km"].iloc[0]),
            "cascade_complex": float(enriched_df["dist_cascade_complex_km"].iloc[0]),
        },
        "estimated_fair_price_amd": round(estimated_price, -2),
        "price_range_1std_amd": [round(lower_1std, -2), round(upper_1std, -2)],
        "anomaly_bounds_2std_amd": [round(lower_2std, -2), round(upper_2std, -2)],
        "valuation_assessment": assessment,
        "risk_flags": risk_flags,
    }
