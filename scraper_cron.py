import sqlite3
import datetime

DB_NAME = "listings.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS web_listings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            latitude REAL,
            longitude REAL,
            area_sqm REAL,
            rooms INTEGER,
            is_renovated INTEGER,
            price_amd REAL,
            is_active INTEGER,
            last_harvested TEXT
        )
    """)
    conn.commit()
    conn.close()

def harvest_weekly_listings():
    """Simulates harvesting new regional listings and pruning obsolete inventory."""
    init_db()
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    now = datetime.datetime.now()
    now_str = now.isoformat() # Convert to standard ISO string to fix Python 3.12+ warning
    
    # Mocking freshly scraped listings
    mock_scraped = [
        (40.1780, 44.5130, 70, 2, 1, 450000, 1, now_str),
        (40.1950, 44.4920, 50, 1, 0, 220000, 1, now_str),
        (40.1830, 44.5270, 110, 3, 1, 720000, 1, now_str)
    ]
    
    cursor.executemany("""
        INSERT INTO web_listings 
        (latitude, longitude, area_sqm, rooms, is_renovated, price_amd, is_active, last_harvested)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, mock_scraped)
    
    # Clear / flag obsolete inventory older than 30 days
    threshold_str = (now - datetime.timedelta(days=30)).isoformat()
    cursor.execute("UPDATE web_listings SET is_active = 0 WHERE last_harvested < ?", (threshold_str,))
    
    conn.commit()
    conn.close()
    
    print(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] Harvest completed clean without warnings.")

if __name__ == "__main__":
    harvest_weekly_listings()
