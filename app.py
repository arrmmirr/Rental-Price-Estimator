import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from geopy.distance import geodesic

# Fixed Municipal Anchor Coordinates (Yerevan Nodes)
NODES = {
    "city_center": (40.1777, 44.5126),       # Republic Square
    "metro_barekamutyun": (40.1983, 44.4904), # Metro Station
    "university_ysu": (40.1818, 44.5262)     # Yerevan State University
}

# 1. Load Trained Artifacts
try:
    model_payload = joblib.load("fair_price_model.joblib")
    pipeline = model_payload["pipeline"]
    feature_cols = model_payload["feature_cols"]
    std_dev = model_payload["price_std_dev"]
except Exception as e:
    raise RuntimeError("Model file 'fair_price_model.joblib' not found. Run train_model.py first!")

# 2. Define Request Schema
class ValuationRequest(BaseModel):
    latitude: float
    longitude: float
    area_sqm: float
    rooms: int
    is_renovated: int = 1
    actual_price_amd: float | None = None  # Optional field to test for fraud/outliers

# 3. Initialize FastAPI App
app = FastAPI(
    title="Algorithmic Rental Housing Market Fair-Price Estimator",
    description="Real estate valuation engine returning price standard deviations and valuation assessments.",
    version="1.0.0"
)

@app.get("/")
def read_root():
    return {"message": "Fair-Price Estimator API is active."}

@app.post("/api/v1/valuation")
def estimate_valuation(request: ValuationRequest):
    # Calculate Geospatial Proximity Features on the fly
    dist_center = geodesic((request.latitude, request.longitude), NODES["city_center"]).km
    dist_metro = geodesic((request.latitude, request.longitude), NODES["metro_barekamutyun"]).km
    dist_ysu = geodesic((request.latitude, request.longitude), NODES["university_ysu"]).km

    # Assemble Feature Array matching trained column order
    input_features = np.array([[
        request.latitude,
        request.longitude,
        request.area_sqm,
        request.rooms,
        request.is_renovated,
        dist_center,
        dist_metro,
        dist_ysu
    ]])

    # Run Model Inference
    estimated_price = float(pipeline.predict(input_features)[0])
    
    # Calculate Statistical Standard Deviation Bounds (±1 sigma)
    lower_bound = max(0, estimated_price - std_dev)
    upper_bound = estimated_price + std_dev

    # Evaluate Outlier / Fraud Risk if actual price is provided
    assessment = "Fair Market Price Range"
    risk_flags = []
    
    if request.actual_price_amd is not None:
        price_diff = request.actual_price_amd - estimated_price
        
        if price_diff > (2 * std_dev):
            assessment = "Predatory Pricing Risk (Overpriced)"
            risk_flags.append(f"Listed price exceeds predicted fair value by > 2σ (+{price_diff:,.0f} AMD)")
        elif price_diff < -(2 * std_dev):
            assessment = "Rental Fraud / Scam Risk (Suspiciously Underpriced)"
            risk_flags.append(f"Listed price is below market value by > 2σ ({price_diff:,.0f} AMD)")

    return {
        "coordinates": {"latitude": request.latitude, "longitude": request.longitude},
        "estimated_fair_price_amd": round(estimated_price, -2),
        "price_range_1std_amd": [round(lower_bound, -2), round(upper_bound, -2)],
        "neighborhood_std_dev_amd": round(std_dev, 2),
        "valuation_assessment": assessment,
        "risk_flags": risk_flags
    }
