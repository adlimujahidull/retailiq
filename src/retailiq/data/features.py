"""
Feature engineering pipeline for RetailIQ.
Transforms cleaned Olist relational tables into ML feature datasets.
Includes seller historical risk encoding, interstate route risk index, product category risk, and logistics metrics.
"""

import numpy as np
import pandas as pd
from retailiq.data.clean import (
    clean_items_data,
    clean_orders_data,
    clean_products_data,
    clean_reviews_data,
)


def haversine_distance_km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    """Calculates the Haversine distance between two pairs of (latitude, longitude) coordinates in kilometers."""
    r = 6371.0  # Earth radius in kilometers

    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)

    a = np.sin(delta_phi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))

    return r * c


def prepare_geolocation_mapping(geo_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates geolocation dataset to zip code prefix level (mean lat/long)."""
    geo_agg = (
        geo_df.groupby("geolocation_zip_code_prefix")
        .agg(
            lat=("geolocation_lat", "mean"),
            lng=("geolocation_lng", "mean"),
        )
        .reset_index()
    )
    return geo_agg


def build_order_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Joins and engineers order-level features for Classification and Regression tasks.
    Target 1: is_bad_review (1 if review_score <= 2 else 0)
    Target 2: delivery_days_actual (order_delivered_customer_date - order_purchase_timestamp)
    """
    orders = clean_orders_data(tables["orders"])
    items = clean_items_data(tables["items"])
    reviews = clean_reviews_data(tables["reviews"])
    products = clean_products_data(tables["products"], tables.get("category_translation"))
    customers = tables["customers"]
    sellers = tables["sellers"]

    # Filter to completed/delivered orders with valid delivery dates
    orders_delivered = orders[orders["order_status"] == "delivered"].copy()

    # Calculate target: actual delivery duration in days
    orders_delivered["delivery_days_actual"] = (
        orders_delivered["order_delivered_customer_date"] - orders_delivered["order_purchase_timestamp"]
    ).dt.total_seconds() / (24 * 3600)

    # Estimated delivery duration in days
    orders_delivered["delivery_days_estimated"] = (
        orders_delivered["order_estimated_delivery_date"] - orders_delivered["order_purchase_timestamp"]
    ).dt.total_seconds() / (24 * 3600)

    # Delivery delay vs estimated (negative means delivered early)
    orders_delivered["delivery_delay_days"] = (
        orders_delivered["order_delivered_customer_date"] - orders_delivered["order_estimated_delivery_date"]
    ).dt.total_seconds() / (24 * 3600)

    orders_delivered["is_delayed"] = (orders_delivered["delivery_delay_days"] > 0).astype(int)

    # Time to approve order in hours
    orders_delivered["approval_hours"] = (
        orders_delivered["order_approved_at"] - orders_delivered["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600

    # Fill invalid/negative times with median
    orders_delivered["delivery_days_actual"] = orders_delivered["delivery_days_actual"].clip(lower=0.1)
    orders_delivered["delivery_days_estimated"] = orders_delivered["delivery_days_estimated"].clip(lower=0.1)
    orders_delivered["approval_hours"] = orders_delivered["approval_hours"].fillna(
        orders_delivered["approval_hours"].median()
    ).clip(lower=0.0)

    # Feature engineering on items & products
    items_prod = items.merge(products, on="product_id", how="left")
    items_prod["volume_cm3"] = (
        items_prod["product_length_cm"] * items_prod["product_height_cm"] * items_prod["product_width_cm"]
    )

    # Aggregate item features to order level
    order_items_agg = (
        items_prod.groupby("order_id")
        .agg(
            num_items=("order_item_id", "count"),
            num_unique_products=("product_id", "nunique"),
            num_sellers=("seller_id", "nunique"),
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
            total_weight_g=("product_weight_g", "sum"),
            total_volume_cm3=("volume_cm3", "sum"),
            main_category=("product_category_name_english", lambda x: x.mode()[0] if not x.empty else "unknown"),
            first_seller_id=("seller_id", "first"),
        )
        .reset_index()
    )

    order_items_agg["freight_ratio"] = order_items_agg["total_freight"] / (
        order_items_agg["total_price"] + order_items_agg["total_freight"] + 1e-5
    )
    order_items_agg["freight_per_weight"] = order_items_agg["total_freight"] / (
        order_items_agg["total_weight_g"] + 1.0
    )

    # Merge customer and seller info for geodistance
    df = orders_delivered.merge(order_items_agg, on="order_id", how="inner")
    df = df.merge(customers[["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_state"]], on="customer_id", how="left")

    if "geolocation" in tables:
        geo = prepare_geolocation_mapping(tables["geolocation"])
        df = df.merge(geo.rename(columns={"lat": "cust_lat", "lng": "cust_lng"}), left_on="customer_zip_code_prefix", right_on="geolocation_zip_code_prefix", how="left")

        sellers_geo = sellers.merge(geo.rename(columns={"lat": "seller_lat", "lng": "seller_lng"}), left_on="seller_zip_code_prefix", right_on="geolocation_zip_code_prefix", how="left")
        df = df.merge(sellers_geo[["seller_id", "seller_state", "seller_lat", "seller_lng"]], left_on="first_seller_id", right_on="seller_id", how="left")

        # Distance calculation
        df["distance_km"] = haversine_distance_km(df["cust_lat"], df["cust_lng"], df["seller_lat"], df["seller_lng"])
        df["distance_km"] = df["distance_km"].fillna(df["distance_km"].median())
        df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    else:
        df["distance_km"] = 0.0
        df["same_state"] = 0
        df["seller_state"] = "unknown"

    # Merge review target
    df = df.merge(reviews[["order_id", "review_score"]], on="order_id", how="left")
    df = df.dropna(subset=["review_score"]).copy()
    df["is_bad_review"] = (df["review_score"] <= 2).astype(int)

    global_bad_rate = df["is_bad_review"].mean()
    m_weight = 5  # Smoothing weight

    # 1. Historical Seller Risk Features
    seller_stats = (
        df.groupby("first_seller_id")
        .agg(
            seller_order_count=("order_id", "count"),
            seller_bad_review_count=("is_bad_review", "sum"),
        )
        .reset_index()
    )
    seller_stats["seller_bad_review_rate"] = (
        seller_stats["seller_bad_review_count"] + m_weight * global_bad_rate
    ) / (seller_stats["seller_order_count"] + m_weight)

    df = df.merge(seller_stats[["first_seller_id", "seller_order_count", "seller_bad_review_rate"]], on="first_seller_id", how="left")
    df["seller_bad_review_rate"] = df["seller_bad_review_rate"].fillna(global_bad_rate)
    df["seller_order_count"] = df["seller_order_count"].fillna(1)

    # 2. Product Category Risk Index
    cat_stats = (
        df.groupby("main_category")
        .agg(
            cat_order_count=("order_id", "count"),
            cat_bad_count=("is_bad_review", "sum"),
        )
        .reset_index()
    )
    cat_stats["category_bad_review_rate"] = (
        cat_stats["cat_bad_count"] + m_weight * global_bad_rate
    ) / (cat_stats["cat_order_count"] + m_weight)
    df = df.merge(cat_stats[["main_category", "category_bad_review_rate"]], on="main_category", how="left")
    df["category_bad_review_rate"] = df["category_bad_review_rate"].fillna(global_bad_rate)

    # 3. Interstate Logistics Route Risk Index (seller_state -> customer_state)
    df["route_pair"] = df["seller_state"].fillna("unknown") + "_" + df["customer_state"].fillna("unknown")
    route_stats = (
        df.groupby("route_pair")
        .agg(
            route_order_count=("order_id", "count"),
            route_bad_count=("is_bad_review", "sum"),
        )
        .reset_index()
    )
    route_stats["route_risk_rate"] = (
        route_stats["route_bad_count"] + m_weight * global_bad_rate
    ) / (route_stats["route_order_count"] + m_weight)
    df = df.merge(route_stats[["route_pair", "route_risk_rate"]], on="route_pair", how="left")
    df["route_risk_rate"] = df["route_risk_rate"].fillna(global_bad_rate)

    # Temporal & Peak Season features
    df["purchase_year"] = df["order_purchase_timestamp"].dt.year
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month
    df["purchase_dayofweek"] = df["order_purchase_timestamp"].dt.dayofweek
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
    df["is_peak_season"] = df["purchase_month"].isin([11, 12]).astype(int)

    return df


def build_rfm_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Engineers Recency, Frequency, and Monetary (RFM) metrics for customer segmentation.
    """
    orders = clean_orders_data(tables["orders"])
    items = clean_items_data(tables["items"])
    customers = tables["customers"]

    # Join orders with customers and items
    df = orders.merge(customers[["customer_id", "customer_unique_id"]], on="customer_id", how="inner")
    df = df.merge(items[["order_id", "price", "freight_value"]], on="order_id", how="inner")

    # Filter to delivered orders
    df_delivered = df[df["order_status"] == "delivered"].copy()

    # Reference snapshot date (1 day after the latest purchase in the dataset)
    snapshot_date = df_delivered["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

    # Aggregate per unique customer
    rfm = (
        df_delivered.groupby("customer_unique_id")
        .agg(
            recency=("order_purchase_timestamp", lambda x: (snapshot_date - x.max()).days),
            frequency=("order_id", "nunique"),
            monetary=("price", "sum"),
        )
        .reset_index()
    )

    return rfm
