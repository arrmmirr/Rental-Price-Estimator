from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health_and_model_info():
    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "healthy"

    res_info = client.get("/api/v1/model-info")
    assert res_info.status_code == 200
    data = res_info.json()
    assert "selected_model" in data
    assert data["dataset_rows"] >= 500


def test_fair_market_valuation():
    payload = {
        "latitude": 40.2010,
        "longitude": 44.5040,
        "area_sqm": 65,
        "rooms": 2,
        "floor": 3,
        "total_floors": 5,
        "building_type": "stone",
        "is_renovated": 1,
    }
    res = client.post("/api/v1/valuation", json=payload)
    assert res.status_code == 200
    body = res.json()

    low_1, high_1 = body["price_range_1std_amd"]
    low_2, high_2 = body["anomaly_bounds_2std_amd"]
    est = body["estimated_fair_price_amd"]

    assert low_2 < low_1 < est < high_1 < high_2
    assert body["valuation_assessment"] == "Fair Market Price Range"
    assert body["risk_flags"] == []


def test_overpriced_anomaly_detection():
    payload = {
        "latitude": 40.1940,
        "longitude": 44.5580,
        "area_sqm": 50,
        "rooms": 2,
        "floor": 5,
        "total_floors": 9,
        "building_type": "panel",
        "is_renovated": 0,
        "actual_price_amd": 950000,
    }
    res = client.post("/api/v1/valuation", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["valuation_assessment"] == "Predatory Pricing Risk (Overpriced)"
    assert len(body["risk_flags"]) == 1


def test_scam_underpriced_detection():
    payload = {
        "latitude": 40.1795,
        "longitude": 44.5130,
        "area_sqm": 80,
        "rooms": 3,
        "floor": 4,
        "total_floors": 10,
        "building_type": "monolith",
        "is_renovated": 1,
        "actual_price_amd": 250000,
    }
    res = client.post("/api/v1/valuation", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["valuation_assessment"] == "Rental Fraud / Scam Risk (Suspiciously Underpriced)"
    assert len(body["risk_flags"]) == 1


def test_out_of_bounds_coordinates_rejected():
    payload = {
        "latitude": 55.7558,  # Outside Yerevan
        "longitude": 37.6173,
        "area_sqm": 60,
        "rooms": 2,
    }
    res = client.post("/api/v1/valuation", json=payload)
    assert res.status_code == 422
