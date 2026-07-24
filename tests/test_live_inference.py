"""
End-to-End Live Model Inference verification script.
"""

from fastapi.testclient import TestClient

from retailiq.api.main import app


def test_full_inference_pipeline():
    with TestClient(app) as client:
        # 1. Health check (Verify models loaded)
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_data = health_res.json()
        print("Health check response:", health_data)
        assert health_data["models_loaded"]["classifier"] is True
        assert health_data["models_loaded"]["regressor"] is True
        assert health_data["models_loaded"]["clustering"] is True

        # 2. Predict Review Risk
        order_payload = {
            "delivery_days_estimated": 18.0,
            "approval_hours": 3.5,
            "num_items": 2,
            "num_unique_products": 2,
            "num_sellers": 1,
            "total_price": 250.0,
            "total_freight": 45.0,
            "total_weight_g": 1200.0,
            "total_volume_cm3": 5000.0,
            "freight_ratio": 0.15,
            "freight_per_weight": 0.037,
            "price_per_item": 125.0,
            "product_density_g_cm3": 0.24,
            "distance_km": 680.0,
            "required_velocity_km_day": 37.7,
            "same_state": 0,
            "is_interstate_delivery": 1,
            "seller_bad_review_rate": 0.22,
            "seller_order_count": 25,
            "category_bad_review_rate": 0.128,
            "route_risk_rate": 0.128,
            "customer_state_bad_review_rate": 0.128,
            "is_peak_season": 1,
            "main_category": "health_beauty",
            "customer_state": "RJ",
        }
        risk_res = client.post("/predict/review-risk", json=order_payload)
        assert risk_res.status_code == 200
        risk_data = risk_res.json()
        print("Review-Risk Prediction:", risk_data)
        assert "bad_review_probability" in risk_data

        # 3. Predict Delivery Time
        deliv_res = client.post("/predict/delivery-time", json=order_payload)
        assert deliv_res.status_code == 200
        deliv_data = deliv_res.json()
        print("Delivery-Time Prediction:", deliv_data)
        assert "predicted_delivery_days" in deliv_data

        # 4. Customer Segment
        rfm_payload = {"recency": 15.0, "frequency": 4, "monetary": 650.0}
        seg_res = client.post("/segment/customer", json=rfm_payload)
        assert seg_res.status_code == 200
        seg_data = seg_res.json()
        print("Customer Segmentation:", seg_data)
        assert "segment_name" in seg_data

        # 5. LLM Explainer
        exp_payload = {
            "prediction_type": "review_risk",
            "bad_review_probability": risk_data["bad_review_probability"],
            "order_details": order_payload,
        }
        exp_res = client.post("/explain", json=exp_payload)
        assert exp_res.status_code == 200
        exp_data = exp_res.json()
        print("LLM Explanation & Action:", exp_data)
        assert "explanation" in exp_data


if __name__ == "__main__":
    test_full_inference_pipeline()
