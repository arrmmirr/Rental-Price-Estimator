import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from features import FEATURE_COLS, add_geospatial_features

st.set_page_config(
    page_title="Yerevan Rental Fair-Price Estimator",
    page_icon="🏢",
    layout="wide",
)

DISTRICT_PRESETS = {
    "Kentron (Republic Square / Cascade)": (40.1795, 44.5130),
    "Arabkir (Komitas / Barekamutyun)": (40.2010, 44.5040),
    "Davtashen": (40.2180, 44.4870),
    "Ajapnyak": (40.1930, 44.4680),
    "Nor Nork": (40.1940, 44.5580),
    "Shengavit": (40.1480, 44.4920),
}


@st.cache_resource
def load_artifacts():
    if not os.path.exists("fair_price_model.joblib") or not os.path.exists("model_metadata.json"):
        import scraper_cron
        import train_model
        scraper_cron.harvest_weekly_listings(1500)
        train_model.main()

    payload = joblib.load("fair_price_model.joblib")
    with open("model_metadata.json", "r") as f:
        metadata = json.load(f)
    return payload["pipeline"], payload["sigma_log"], metadata


pipeline, sigma_log, metadata = load_artifacts()

st.title("Yerevan Algorithmic Rental Fair-Price Estimator")
st.caption(
    f"Active Model: **{metadata['selected_model']}** | "
    f"Training Records: **{metadata['dataset_rows']:,}** | "
    f"Holdout R²: **{metadata['test_metrics_amd']['r2']:.4f}**"
)

col_input, col_output = st.columns([1.05, 1.25], gap="large")

with col_input:
    st.subheader("Property Parameters")
    district = st.selectbox("District Preset", list(DISTRICT_PRESETS.keys()))
    default_lat, default_lon = DISTRICT_PRESETS[district]

    c1, c2 = st.columns(2)
    latitude = c1.number_input("Latitude", min_value=40.10, max_value=40.25, value=default_lat, format="%.4f")
    longitude = c2.number_input("Longitude", min_value=44.40, max_value=44.60, value=default_lon, format="%.4f")

    c3, c4 = st.columns(2)
    area_sqm = c3.slider("Area (m²)", min_value=25, max_value=220, value=75)
    rooms = c4.selectbox("Rooms", [1, 2, 3, 4, 5], index=1)

    c5, c6 = st.columns(2)
    building_type = c5.selectbox("Building Type", ["monolith", "stone", "panel"])
    is_renovated = c6.radio("Condition", [1, 0], format_func=lambda x: "Renovated" if x == 1 else "Needs Repair", horizontal=True)

    c7, c8 = st.columns(2)
    total_floors = c7.slider("Total Building Floors", min_value=1, max_value=25, value=9)
    floor = c8.slider("Apartment Floor", min_value=1, max_value=total_floors, value=min(4, total_floors))

    st.divider()
    check_listing = st.checkbox("Compare against an asking price (Fraud / Overpricing Check)", value=True)
    actual_price_amd = None
    if check_listing:
        actual_price_amd = st.number_input(
            "Listed Asking Price (AMD / month)", min_value=50000, max_value=5000000, value=550000, step=10000
        )

# Run inference
input_df = pd.DataFrame([{
    "latitude": latitude,
    "longitude": longitude,
    "area_sqm": area_sqm,
    "rooms": rooms,
    "floor": floor,
    "total_floors": total_floors,
    "building_type": building_type,
    "is_renovated": is_renovated,
}])
enriched_df = add_geospatial_features(input_df)[FEATURE_COLS]

pred_log = float(pipeline.predict(enriched_df)[0])
est_amd = round(float(np.exp(pred_log)), -2)
low_1, high_1 = round(float(np.exp(pred_log - sigma_log)), -2), round(float(np.exp(pred_log + sigma_log)), -2)
low_2, high_2 = round(float(np.exp(pred_log - 2 * sigma_log)), -2), round(float(np.exp(pred_log + 2 * sigma_log)), -2)

with col_output:
    st.subheader("Valuation & Risk Assessment")
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated Fair Rent", f"{est_amd:,.0f} AMD")
    m2.metric("Fair Range (±1σ)", f"{low_1:,.0f} – {high_1:,.0f}")
    m3.metric("Anomaly Bounds (±2σ)", f"{low_2:,.0f} – {high_2:,.0f}")

    if actual_price_amd is not None:
        diff = actual_price_amd - est_amd
        pct = (diff / est_amd) * 100
        if actual_price_amd > high_2:
            st.error(f"**Predatory Pricing Risk (Overpriced):** Asking price is **+{diff:,.0f} AMD (+{pct:.1f}%)** above fair value (> +2σ).")
        elif actual_price_amd < low_2:
            st.warning(f"**Rental Fraud / Scam Risk (Suspiciously Underpriced):** Asking price is **{diff:,.0f} AMD ({pct:.1f}%)** below fair value (< -2σ).")
        else:
            st.success(f"**Fair Market Price Range:** Asking price is within normal variance (**{diff:+,.0f} AMD / {pct:+.1f}%**).")

    st.markdown("**Municipal Anchor Distances**")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Republic Sq.", f"{enriched_df['dist_city_center_km'].iloc[0]:.2f} km")
    d2.metric("Cascade", f"{enriched_df['dist_cascade_complex_km'].iloc[0]:.2f} km")
    d3.metric("Barekamutyun", f"{enriched_df['dist_metro_barekamutyun_km'].iloc[0]:.2f} km")
    d4.metric("YSU", f"{enriched_df['dist_university_ysu_km'].iloc[0]:.2f} km")

    map_df = pd.DataFrame([{"lat": latitude, "lon": longitude}])
    st.map(map_df, zoom=13)
