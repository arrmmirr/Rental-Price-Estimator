import os
import json
import sqlite3
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from features import FEATURE_COLS, add_geospatial_features
from ontology import parse_property_description, classify_municipal_tier

DB_NAME = "listings.db"

try:
    model_payload = joblib.load("fair_price_model.joblib")
    pipeline = model_payload["pipeline"]
    sigma_log = model_payload["sigma_log"]
    best_model_name = model_payload.get("best_model_name", "Regressor")
except Exception as e:
    raise RuntimeError(
        "Model file 'fair_price_model.joblib' not found. Run 'python train_model.py' first!"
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
    description: str | None = Field(None, description="Optional listing text parsed by the municipal ontology")
    actual_price_amd: float | None = Field(None, gt=0, description="Optional asking rent in AMD to check for anomalies")


app = FastAPI(
    title="Algorithmic Rental Housing Market Fair-Price Estimator",
    description="Yerevan real estate valuation engine with municipal ontology, neighborhood price indexes, and ±2σ anomaly review queues.",
    version="2.1.0",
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


@app.get("/api/v1/neighborhood-index")
def get_neighborhood_price_index():
    """Computes real-time neighborhood price indexes (AMD/m² and relative index vs. city baseline)."""
    if not os.path.exists(DB_NAME):
        return {"city_baseline_amd_per_sqm": 0, "neighborhoods": []}

    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql("SELECT district, area_sqm, price_amd FROM web_listings WHERE is_active = 1", conn)
    conn.close()

    if df.empty:
        return {"city_baseline_amd_per_sqm": 0, "neighborhoods": []}

    df["price_per_sqm"] = df["price_amd"] / df["area_sqm"]
    city_median_sqm = float(df["price_per_sqm"].median())

    grouped = (
        df.groupby("district")
        .agg(
            active_listings=("price_amd", "count"),
            median_monthly_rent_amd=("price_amd", "median"),
            median_amd_per_sqm=("price_per_sqm", "median"),
        )
        .reset_index()
    )
    grouped["neighborhood_price_index"] = (grouped["median_amd_per_sqm"] / city_median_sqm * 100).round(1)
    grouped["median_monthly_rent_amd"] = grouped["median_monthly_rent_amd"].round(-2)
    grouped["median_amd_per_sqm"] = grouped["median_amd_per_sqm"].round(0)
    grouped = grouped.sort_values("neighborhood_price_index", ascending=False)

    return {
        "city_baseline_amd_per_sqm": round(city_median_sqm, 0),
        "index_base": 100.0,
        "neighborhoods": grouped.to_dict(orient="records"),
    }


@app.get("/api/v1/review-queue")
def get_review_queue(limit: int = 25):
    """Returns outliers pushed to the processing review queue by scheduled harvest jobs."""
    if not os.path.exists(DB_NAME):
        return {"count": 0, "items": []}

    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql(f"SELECT * FROM review_queue ORDER BY ABS(deviation_pct) DESC LIMIT {int(limit)}", conn)
    conn.close()
    return {"count": len(df), "items": df.to_dict(orient="records")}


@app.post("/api/v1/valuation")
def estimate_valuation(request: ValuationRequest):
    parsed_desc = parse_property_description(request.description)
    effective_bldg = parsed_desc["inferred_building_type"] or request.building_type
    effective_renov = parsed_desc["inferred_renovated"] if parsed_desc["inferred_renovated"] is not None else request.is_renovated

    raw_df = pd.DataFrame([{
        "latitude": request.latitude,
        "longitude": request.longitude,
        "area_sqm": request.area_sqm,
        "rooms": request.rooms,
        "floor": min(request.floor, request.total_floors),
        "total_floors": request.total_floors,
        "building_type": effective_bldg,
        "is_renovated": effective_renov,
    }])

    enriched_df = add_geospatial_features(raw_df)[FEATURE_COLS]
    dist_center = float(enriched_df["dist_city_center_km"].iloc[0])
    dist_metro = float(enriched_df["dist_metro_barekamutyun_km"].iloc[0])
    dist_ysu = float(enriched_df["dist_university_ysu_km"].iloc[0])
    dist_cascade = float(enriched_df["dist_cascade_complex_km"].iloc[0])

    municipal_tier = classify_municipal_tier(dist_center, dist_metro, dist_ysu)

    pred_log = float(pipeline.predict(enriched_df)[0])
    estimated_price = float(np.exp(pred_log))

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
        "municipal_ontology": {
            "value_tier": municipal_tier,
            "parsed_description_traits": parsed_desc["detected_traits"],
            "effective_building_type": effective_bldg,
            "effective_is_renovated": effective_renov,
        },
        "distances_km": {
            "city_center": dist_center,
            "metro_barekamutyun": dist_metro,
            "university_ysu": dist_ysu,
            "cascade_complex": dist_cascade,
        },
        "estimated_fair_price_amd": round(estimated_price, -2),
        "price_range_1std_amd": [round(lower_1std, -2), round(upper_1std, -2)],
        "anomaly_bounds_2std_amd": [round(lower_2std, -2), round(upper_2std, -2)],
        "valuation_assessment": assessment,
        "risk_flags": risk_flags,
    }
