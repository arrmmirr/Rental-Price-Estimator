import numpy as np
import pandas as pd
from features import add_geospatial_features

DISTRICTS = {
    "Kentron":   {"lat": 40.1795, "lon": 44.5130, "mult": 1.25},
    "Arabkir":   {"lat": 40.2010, "lon": 44.5040, "mult": 1.05},
    "Davtashen": {"lat": 40.2180, "lon": 44.4870, "mult": 0.90},
    "Ajapnyak":  {"lat": 40.1930, "lon": 44.4680, "mult": 0.85},
    "Nor Nork":  {"lat": 40.1940, "lon": 44.5580, "mult": 0.82},
    "Shengavit": {"lat": 40.1480, "lon": 44.4920, "mult": 0.80},
}

BUILDING_MULT = {
    "monolith": 1.18,
    "stone": 1.05,
    "panel": 0.90,
}


def generate_mock_listings(num_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    district_names = list(DISTRICTS.keys())
    district_probs = [0.28, 0.24, 0.12, 0.12, 0.12, 0.12]
    chosen_districts = rng.choice(district_names, size=num_samples, p=district_probs)

    latitudes = np.array([DISTRICTS[d]["lat"] + rng.normal(0, 0.0065) for d in chosen_districts])
    longitudes = np.array([DISTRICTS[d]["lon"] + rng.normal(0, 0.0085) for d in chosen_districts])

    area_sqm = rng.integers(32, 165, size=num_samples)
    rooms = np.clip((area_sqm // 32) + rng.integers(0, 2, size=num_samples), 1, 5)
    building_types = rng.choice(["monolith", "stone", "panel"], size=num_samples, p=[0.35, 0.35, 0.30])
    renovated = rng.choice([0, 1], size=num_samples, p=[0.22, 0.78])

    total_floors = np.where(
        building_types == "monolith",
        rng.integers(9, 19, size=num_samples),
        np.where(building_types == "stone", rng.integers(4, 6, size=num_samples), rng.integers(5, 10, size=num_samples)),
    )
    floors = np.array([rng.integers(1, tf + 1) for tf in total_floors])

    df = pd.DataFrame({
        "district": chosen_districts,
        "latitude": np.round(latitudes, 6),
        "longitude": np.round(longitudes, 6),
        "area_sqm": area_sqm,
        "rooms": rooms,
        "floor": floors,
        "total_floors": total_floors,
        "building_type": building_types,
        "is_renovated": renovated,
    })

    df = add_geospatial_features(df)

    base_sqm_rate = np.maximum(6800 - (df["dist_city_center_km"] * 650), 2800)
    dist_mult = np.array([DISTRICTS[d]["mult"] for d in df["district"]])
    bldg_mult = np.array([BUILDING_MULT[b] for b in df["building_type"]])

    floor_factor = np.where(
        (df["floor"] == df["total_floors"]) & (df["building_type"] != "monolith"),
        0.93,
        np.where(df["floor"] == 1, 0.95, 1.0),
    )

    raw_rent = (
        df["area_sqm"] * base_sqm_rate * dist_mult * bldg_mult * floor_factor
        + (df["rooms"] * 25000)
        + (df["is_renovated"] * 65000)
    )
    noise = rng.normal(0, raw_rent * 0.07)
    df["price_amd"] = np.round(np.maximum(raw_rent + noise, 150000), -3)

    return df


if __name__ == "__main__":
    df_enriched = generate_mock_listings(1500)
    df_enriched.to_csv("listings_dataset.csv", index=False)
    print(f"Generated {len(df_enriched)} enriched listings in 'listings_dataset.csv'.")
