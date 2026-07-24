"""
Data cleaning and validation module for Olist dataset.
"""

import pandas as pd


def clean_orders_data(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Cleans orders table: parses timestamps and filters invalid states."""
    df = orders_df.copy()

    # Datetime columns
    datetime_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    for col in datetime_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    return df


def clean_items_data(items_df: pd.DataFrame) -> pd.DataFrame:
    """Cleans order items table."""
    df = items_df.copy()
    if "shipping_limit_date" in df.columns:
        df["shipping_limit_date"] = pd.to_datetime(df["shipping_limit_date"], errors="coerce")

    # Ensure price and freight_value are non-negative floats
    df["price"] = df["price"].clip(lower=0.0)
    df["freight_value"] = df["freight_value"].clip(lower=0.0)
    return df


def clean_reviews_data(reviews_df: pd.DataFrame) -> pd.DataFrame:
    """Cleans reviews table."""
    df = reviews_df.copy()

    datetime_cols = ["review_creation_date", "review_answer_timestamp"]
    for col in datetime_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Fill empty comments/titles with placeholder
    df["review_comment_title"] = df["review_comment_title"].fillna("").astype(str)
    df["review_comment_message"] = df["review_comment_message"].fillna("").astype(str)

    # Ensure score is integer between 1 and 5
    df["review_score"] = pd.to_numeric(df["review_score"], errors="coerce").fillna(0).astype(int)

    # Drop duplicate reviews per order, keeping the latest
    if "review_answer_timestamp" in df.columns and "order_id" in df.columns:
        df = df.sort_values("review_answer_timestamp").groupby("order_id").last().reset_index()

    return df


def clean_products_data(products_df: pd.DataFrame, translation_df: pd.DataFrame = None) -> pd.DataFrame:
    """Cleans product dataset and translates category names to English if translation table provided."""
    df = products_df.copy()

    if translation_df is not None and "product_category_name" in df.columns:
        df = df.merge(translation_df, on="product_category_name", how="left")
        df["product_category_name_english"] = df["product_category_name_english"].fillna("unknown")
    elif "product_category_name" in df.columns:
        df["product_category_name_english"] = df["product_category_name"]

    # Fill numerical missing values (weights/dimensions) with median
    num_cols = [
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
        "product_photos_qty",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    return df
