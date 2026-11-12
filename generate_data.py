import numpy as np
import pandas as pd
from geopy.distance import geodesic

# Fixed Municipal Anchor Coordinates (Yerevan Nodes)
NODES = {
    "city_center": (40.1777, 44.5126),       # Republic Square
    "metro_barekamutyun": (40.1983, 44.4904), # Metro Station
    "university_ysu": (40.1818, 44.5262)     # Yerevan State University
}

def generate_mock_listings(num_samples=1000):
    np.random.seed(42)
    
    # Random sampling across Yerevan coordinates
    latitudes = np.random.uniform(40.1500, 40.2100, num_samples)
    longitudes = np.random.uniform(44.4700, 44.5400, num_samples)
    area_sqm = np.random.randint(35, 140, num_samples)
    rooms = np.random.randint(1, 4, num_samples)
    renovated = np.random.choice([0, 1], size=num_samples, p=[0.25, 0.75])
    
    # Compute center distance (in km)
    center_dist = np.array([
        geodesic((lat, lon), NODES["city_center"]).km 
        for lat, lon in zip(latitudes, longitudes)
    ])
    
    # Monthly Rental Rate per sqm: ~6,500 AMD/sqm in center down to ~3,000 AMD/sqm outside
    sqm_rent_rate = 6500 - (center_dist * 800)
    sqm_rent_rate = np.maximum(sqm_rent_rate, 3000) # Minimum rental floor rate
    
    # Total monthly rent in AMD
    monthly_rent = (area_sqm * sqm_rent_rate) + (rooms * 30000) + (renovated * 70000) + np.random.normal(0, 35000, num_samples)
    monthly_rent = np.maximum(monthly_rent, 180000) # Floor monthly rent in AMD
    
    df = pd.DataFrame({
        "latitude": latitudes,
        "longitude": longitudes,
        "area_sqm": area_sqm,
        "rooms": rooms,
        "is_renovated": renovated,
        "price_amd": np.round(monthly_rent, -3)
    })
    
    return df

def add_geospatial_features(df):
    """Calculates distance in km from property to key municipal nodes."""
    for node_name, node_coords in NODES.items():
        df[f"dist_{node_name}_km"] = df.apply(
            lambda row: geodesic((row["latitude"], row["longitude"]), node_coords).km, 
            axis=1
        )
    return df

if __name__ == "__main__":
    df_raw = generate_mock_listings(1000)
    df_enriched = add_geospatial_features(df_raw)
    
    df_enriched.to_csv("listings_dataset.csv", index=False)
    print("Dataset created successfully with geospatial features!")
    print(df_enriched.head())
