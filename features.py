import pandas as pd
from geopy.distance import geodesic

# Fixed Municipal Anchor Coordinates (Yerevan Nodes)
NODES = {
    "city_center": (40.1777, 44.5126),        # Republic Square
    "metro_barekamutyun": (40.1983, 44.4904), # Barekamutyun Metro Station
    "university_ysu": (40.1818, 44.5262),     # Yerevan State University
    "cascade_complex": (40.1912, 44.5155),    # Cascade Complex
}

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "area_sqm",
    "rooms",
    "floor",
    "total_floors",
    "is_renovated",
    "dist_city_center_km",
    "dist_metro_barekamutyun_km",
    "dist_university_ysu_km",
    "dist_cascade_complex_km",
]

CATEGORICAL_FEATURES = ["building_type"]

FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_geospatial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates geodesic distance in km from property coordinates to Yerevan municipal nodes."""
    df = df.copy()
    for node_name, node_coords in NODES.items():
        df[f"dist_{node_name}_km"] = df.apply(
            lambda row: round(
                geodesic((row["latitude"], row["longitude"]), node_coords).km, 4
            ),
            axis=1,
        )
    return df
