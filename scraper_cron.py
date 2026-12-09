import sqlite3
import datetime
from generate_data import generate_mock_listings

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
    conn.commit()
    conn.close()


def harvest_weekly_listings(seed_count: int = 1500):
    init_db(reset=True)
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    now = datetime.datetime.now()
    now_str = now.isoformat()

    df = generate_mock_listings(num_samples=seed_count, seed=42)
    df["is_active"] = 1
    df["last_harvested"] = now_str

    cols = [
        "district", "latitude", "longitude", "area_sqm", "rooms",
        "floor", "total_floors", "building_type", "is_renovated",
        "price_amd", "is_active", "last_harvested",
    ]
    df[cols].to_sql("web_listings", conn, if_exists="append", index=False)

    threshold_str = (now - datetime.timedelta(days=30)).isoformat()
    cursor.execute("UPDATE web_listings SET is_active = 0 WHERE last_harvested < ?", (threshold_str,))

    active_count = cursor.execute("SELECT COUNT(*) FROM web_listings WHERE is_active = 1").fetchone()[0]
    conn.commit()
    conn.close()

    print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] Harvest completed: {active_count} active listings stored in '{DB_NAME}'.")


if __name__ == "__main__":
    harvest_weekly_listings(1500)
