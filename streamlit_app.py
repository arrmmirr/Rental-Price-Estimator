import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import folium
from folium.template import Template
from streamlit_folium import st_folium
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

# Set this to 3 to require three quick clicks at the same spot.
CLICKS_REQUIRED = 1
LAT_MIN, LAT_MAX = 40.10, 40.25
LON_MIN, LON_MAX = 44.40, 44.60


def reset_map_view():
    """Recenter the map after a district change or a manual edit."""
    state = st.session_state
    state.map_origin = (state.latitude, state.longitude)
    state.map_error = False


def use_district():
    state = st.session_state
    if state.district_preset is not None:
        state.latitude, state.longitude = DISTRICT_PRESETS[state.district_preset]
        reset_map_view()


def use_manual_coordinates():
    st.session_state.district_preset = None
    reset_map_view()


def use_map_click():
    # A callback runs before Streamlit recreates the number inputs.
    state = st.session_state
    point = (state.get("apartment_map") or {}).get("last_clicked")
    if not point:
        return
    lat, lon = point["lat"], point["lng"]
    state.map_error = not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX)
    if state.map_error:
        return  # Keep the last valid estimate.
    state.latitude, state.longitude = round(lat, 6), round(lon, 6)
    state.district_preset = None


def show_location_picker(latitude, longitude):
    # Only the marker changes on a click, so the current zoom and pan survive.
    city_map = folium.Map(
        location=st.session_state.map_origin, zoom_start=15, min_zoom=11,
        max_bounds=True, min_lat=LAT_MIN, max_lat=LAT_MAX,
        min_lon=LON_MIN, max_lon=LON_MAX, double_click_zoom=False,
        control_scale=True,
    )
    if CLICKS_REQUIRED == 3:
        # Count clicks here in the browser, before Streamlit combines rapid events.
        gate = folium.MacroElement()
        gate._template = Template("""
        {% macro script(this, kwargs) %}
        (() => {
            const area = {{ this._parent.get_name() }}.getContainer();
            let first = null, count = 0;
            area.addEventListener("click", e => {
                if (e.target.closest(".leaflet-control")) return;
                if (!first || e.timeStamp - first.timeStamp > 1200 ||
                    Math.hypot(e.clientX - first.clientX, e.clientY - first.clientY) > 15) {
                    first = e;
                    count = 0;
                }
                if (++count < 3) e.stopImmediatePropagation();
                else first = null;
            }, true);
        })();
        {% endmacro %}
        """)
        gate.add_to(city_map)

    pin = folium.FeatureGroup(name="Selected apartment")
    # Draw the pin inline so it does not depend on a separate marker image.
    icon = folium.DivIcon(
        icon_size=(26, 34), icon_anchor=(13, 34),
        html="""<svg width="26" height="34" viewBox="0 0 26 34">
            <path d="M13 33 C10 28 1 19 1 13 A12 12 0 1 1 25 13 C25 19 16 28 13 33Z"
                  fill="#ce2844" stroke="white" stroke-width="1.5"/>
            <circle cx="13" cy="13" r="4.5" fill="white"/>
        </svg>""",
    )
    folium.Marker([latitude, longitude], icon=icon, tooltip="Selected apartment",
                  interactive=False).add_to(pin)
    action = "Click three times quickly" if CLICKS_REQUIRED == 3 else "Click or tap once"
    st.markdown("**Apartment location**")
    st.caption(f"{action} on the building to update the coordinates and rent. Use + or − to zoom.")
    st_folium(
        city_map, key="apartment_map", height=355, use_container_width=True,
        feature_group_to_add=pin, returned_objects=["last_clicked"],
        on_change=use_map_click,
    )
    if st.session_state.map_error:
        st.warning("Outside the supported area. Your previous location is still selected.")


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

if "map_origin" not in st.session_state:
    st.session_state.district_preset = next(iter(DISTRICT_PRESETS))
    use_district()

with col_input:
    st.subheader("Property Parameters")
    st.selectbox(
        "District Preset", list(DISTRICT_PRESETS), index=None,
        placeholder="Custom location — select a district to reset",
        key="district_preset", on_change=use_district,
    )
    st.caption("Use the map to select the apartment, or enter the coordinates below.")

    c1, c2 = st.columns(2)
    latitude = c1.number_input(
        "Latitude", LAT_MIN, LAT_MAX, step=0.0001, format="%.6f",
        key="latitude", on_change=use_manual_coordinates,
    )
    longitude = c2.number_input(
        "Longitude", LON_MIN, LON_MAX, step=0.0001, format="%.6f",
        key="longitude", on_change=use_manual_coordinates,
    )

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

    show_location_picker(latitude, longitude)
