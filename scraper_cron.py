import os
import sqlite3
import datetime
import joblib
import numpy as np
import pandas as pd
from generate_data import generate_mock_listings
from features import FEATURE_COLS, add_geospatial_features

DB_NAME = "listings.db"


def init_db(reset: bool = False):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    if reset:
        cursor.execute("DROP TABLE IF EXISTS web_listings")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS web_listings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            district TEXT,
            latitude REAL,
            longitude REAL,
            area_sqm REAL,
            rooms INTEGER,
            floor INTEGER,
            total_floors INTEGER,
            building_type TEXT,
            is_renovated INTEGER,
            price_amd REAL,
            is_active INTEGER,
            last_harvested TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS review_queue (
            queue_id INTEGER PRIMARY KEY AUTOINCREMENT,
            listing_id INTEGER,
            district TEXT,
            listed_price_amd REAL,
            estimated_fair_price_amd REAL,
            deviation_pct REAL,
            flag_reason TEXT,
            status TEXT DEFAULT 'PENDING_REVIEW',
            flagged_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def push_outliers_to_review_queue():
    """Evaluates active listings against the trained model and pushes ±2σ anomalies to review_queue."""
    if not os.path.exists("fair_price_model.joblib"):
        return 0

    payload = joblib.load("fair_price_model.joblib")
    pipeline = payload["pipeline"]
    sigma_log = payload["sigma_log"]

    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql("SELECT * FROM web_listings WHERE is_active = 1", conn)
    if df.empty:
        conn.close()
        return 0

    enriched = add_geospatial_features(df)
    pred_log = pipeline.predict(enriched[FEATURE_COLS])
    est_price = np.exp(pred_log)
    upper_2std = np.exp(pred_log + 2 * sigma_log)
    lower_2std = np.exp(pred_log - 2 * sigma_log)

    now_str = datetime.datetime.now().isoformat()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM review_queue")

    flagged_rows = []
    for idx, row in df.iterrows():
        price = row["price_amd"]
        fair = float(est_price[idx])
        pct = ((price - fair) / fair) * 100
        if price > upper_2std[idx]:
            flagged_rows.append((
                int(row["id"]), row["district"], float(price), round(fair, -2),
                round(pct, 1), "Predatory Pricing (> +2σ)", "PENDING_REVIEW", now_str
            ))
        elif price < lower_2std[idx]:
            flagged_rows.append((
                int(row["id"]), row["district"], float(price), round(fair, -2),
                round(pct, 1), "Rental Fraud / Scam Risk (< -2σ)", "PENDING_REVIEW", now_str
            ))

    cursor.executemany("""
        INSERT INTO review_queue (
            listing_id, district, listed_price_amd, estimated_fair_price_amd,
            deviation_pct, flag_reason, status, flagged_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, flagged_rows)

    conn.commit()
    conn.close()
    return len(flagged_rows)


def harvest_weekly_listings(seed_count: int = 1500):
    init_db(reset=True)
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    now = datetime.datetime.now()
    now_str = now.isoformat()

    df = generate_mock_listings(num_samples=seed_count, seed=42)
    # Inject 8 synthetic market anomalies so the review queue is demonstrably populated
    df.loc[0:3, "price_amd"] = df.loc[0:3, "price_amd"] * 1.45
    df.loc[4:7, "price_amd"] = df.loc[4:7, "price_amd"] * 0.55
    df["is_active"] = 1
    df["last_harvested"] = now_str

    cols = [
        "district", "latitude", "longitude", "area_sqm", "rooms",
        "floor", "total_floors", "building_type", "is_renovated",
        "price_amd", "is_active", "last_harvested",
    ]
    df[cols].to_sql("web_listings", conn, if_exists="append", index=False)

    # Clear obsolete inventory records older than 30 days
    threshold_str = (now - datetime.timedelta(days=30)).isoformat()
    cursor.execute("UPDATE web_listings SET is_active = 0 WHERE last_harvested < ?", (threshold_str,))

    active_count = cursor.execute("SELECT COUNT(*) FROM web_listings WHERE is_active = 1").fetchone()[0]
    conn.commit()
    conn.close()

    queued = push_outliers_to_review_queue()
    print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] Harvest completed: {active_count} active listings, {queued} outliers pushed to review_queue.")


if __name__ == "__main__":
    harvest_weekly_listings(1500)
