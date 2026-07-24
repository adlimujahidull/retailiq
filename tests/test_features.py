"""
Unit tests for data pipeline cleaning and feature engineering functions.
"""

import pandas as pd
import pytest

from retailiq.data.clean import clean_orders_data, clean_reviews_data
from retailiq.data.features import haversine_distance_km


def test_haversine_distance():
    # Distance between Sao Paulo (lat: -23.55, lng: -46.63) and Rio de Janeiro (lat: -22.90, lng: -43.17) ~ 360km
    sp_lat, sp_lng = -23.5505, -46.6333
    rio_lat, rio_lng = -22.9068, -43.1729

    dist = haversine_distance_km(
        pd.Series([sp_lat]), pd.Series([sp_lng]), pd.Series([rio_lat]), pd.Series([rio_lng])
    ).iloc[0]

    assert 340 < dist < 380


def test_clean_orders_data():
    raw_orders = pd.DataFrame(
        {
            "order_id": ["order_1"],
            "customer_id": ["cust_1"],
            "order_status": ["delivered"],
            "order_purchase_timestamp": ["2018-01-01 10:00:00"],
            "order_delivered_customer_date": ["2018-01-05 15:00:00"],
        }
    )

    cleaned = clean_orders_data(raw_orders)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["order_purchase_timestamp"])
    assert pd.api.types.is_datetime64_any_dtype(cleaned["order_delivered_customer_date"])


def test_clean_reviews_data():
    raw_reviews = pd.DataFrame(
        {
            "review_id": ["r1", "r2"],
            "order_id": ["order_1", "order_1"],
            "review_score": [1, 5],
            "review_comment_title": [None, "Good"],
            "review_comment_message": ["Bad service", None],
            "review_answer_timestamp": ["2018-01-06 10:00:00", "2018-01-07 10:00:00"],
        }
    )

    cleaned = clean_reviews_data(raw_reviews)
    # Deduplication keeps the latest review per order
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["review_score"] == 5
    assert cleaned.iloc[0]["review_comment_title"] == "Good"
