"""
Unit tests for FastAPI endpoints using TestClient.
"""

from fastapi.testclient import TestClient

from retailiq.api.main import app

client = TestClient(app)


def test_health_check_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "models_loaded" in data


def test_explain_endpoint():
    payload = {
        "prediction_type": "review_risk",
        "bad_review_probability": 0.82,
        "order_details": {
            "delivery_days_estimated": 20.0,
            "freight_ratio": 0.35,
            "distance_km": 850.0,
        },
    }
    response = client.post("/explain", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "explanation" in data
    assert "recommended_action" in data
    assert len(data["explanation"]) > 5
