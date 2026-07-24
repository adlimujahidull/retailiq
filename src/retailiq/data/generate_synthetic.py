"""
Synthetic Olist Dataset Generator for offline development, pipeline testing, and reproducible ML benchmarks.
Creates synthetic Olist relational CSV tables in data/raw/ matching realistic schemas and relationships.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from retailiq.config import OLIST_FILES, RAW_DATA_DIR, SEED


def generate_synthetic_olist_data(num_orders: int = 5000, raw_dir=RAW_DATA_DIR):
    """Generates synthetic Olist CSV dataset matching the 9 original table schemas."""
    np.random.seed(SEED)
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating synthetic Olist dataset ({num_orders} orders)...")

    # 1. Customers
    num_customers = int(num_orders * 0.9)
    customer_ids = [f"cust_{i:05d}" for i in range(num_customers)]
    customer_unique_ids = [f"unique_cust_{i:05d}" for i in range(int(num_customers * 0.85))]
    states = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "PE", "CE"]

    customers_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "customer_unique_id": np.random.choice(customer_unique_ids, num_customers),
            "customer_zip_code_prefix": np.random.randint(1000, 9999, num_customers),
            "customer_city": "sao paulo",
            "customer_state": np.random.choice(states, num_customers, p=[0.4, 0.15, 0.1, 0.08, 0.07, 0.05, 0.05, 0.05, 0.05]),
        }
    )
    customers_df.to_csv(raw_dir / OLIST_FILES["customers"], index=False)

    # 2. Sellers
    num_sellers = 200
    seller_ids = [f"seller_{i:04d}" for i in range(num_sellers)]
    sellers_df = pd.DataFrame(
        {
            "seller_id": seller_ids,
            "seller_zip_code_prefix": np.random.randint(1000, 9999, num_sellers),
            "seller_city": "sao paulo",
            "seller_state": np.random.choice(states, num_sellers, p=[0.5, 0.15, 0.1, 0.05, 0.05, 0.05, 0.04, 0.03, 0.03]),
        }
    )
    sellers_df.to_csv(raw_dir / OLIST_FILES["sellers"], index=False)

    # 3. Category Translation
    categories_eng = [
        "health_beauty",
        "bed_bath_table",
        "sports_leisure",
        "computers_accessories",
        "furniture_decor",
        "watches_gifts",
        "housewares",
        "auto",
    ]
    translation_df = pd.DataFrame(
        {
            "product_category_name": [f"cat_{c}" for c in categories_eng],
            "product_category_name_english": categories_eng,
        }
    )
    translation_df.to_csv(raw_dir / OLIST_FILES["category_translation"], index=False)

    # 4. Products
    num_products = 500
    product_ids = [f"prod_{i:04d}" for i in range(num_products)]
    products_df = pd.DataFrame(
        {
            "product_id": product_ids,
            "product_category_name": np.random.choice(translation_df["product_category_name"], num_products),
            "product_name_lenght": np.random.randint(20, 60, num_products),
            "product_description_lenght": np.random.randint(100, 1000, num_products),
            "product_photos_qty": np.random.randint(1, 5, num_products),
            "product_weight_g": np.random.uniform(100, 5000, num_products).round(1),
            "product_length_cm": np.random.uniform(10, 50, num_products).round(1),
            "product_height_cm": np.random.uniform(5, 30, num_products).round(1),
            "product_width_cm": np.random.uniform(10, 40, num_products).round(1),
        }
    )
    products_df.to_csv(raw_dir / OLIST_FILES["products"], index=False)

    # 5. Geolocation
    geo_df = pd.DataFrame(
        {
            "geolocation_zip_code_prefix": np.random.randint(1000, 9999, 1000),
            "geolocation_lat": np.random.uniform(-30.0, -5.0, 1000).round(4),
            "geolocation_lng": np.random.uniform(-55.0, -35.0, 1000).round(4),
            "geolocation_city": "sao paulo",
            "geolocation_state": "SP",
        }
    )
    geo_df.to_csv(raw_dir / OLIST_FILES["geolocation"], index=False)

    # 6. Orders
    order_ids = [f"order_{i:06d}" for i in range(num_orders)]
    start_date = datetime(2017, 1, 1)

    purchase_dates = [start_date + timedelta(minutes=int(m)) for m in np.random.uniform(0, 500000, num_orders)]
    approved_dates = [p + timedelta(hours=float(np.random.exponential(2.0))) for p in purchase_dates]

    # Delays & actual delivery
    actual_delivery_days = np.random.exponential(10.0, num_orders) + 2.0
    estimated_delivery_days = actual_delivery_days + np.random.normal(3.0, 4.0, num_orders)

    delivered_dates = [p + timedelta(days=float(d)) for p, d in zip(purchase_dates, actual_delivery_days)]
    estimated_dates = [p + timedelta(days=float(e)) for p, e in zip(purchase_dates, estimated_delivery_days)]

    orders_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "customer_id": np.random.choice(customers_df["customer_id"], num_orders),
            "order_status": "delivered",
            "order_purchase_timestamp": [d.strftime("%Y-%m-%d %H:%M:%S") for d in purchase_dates],
            "order_approved_at": [d.strftime("%Y-%m-%d %H:%M:%S") for d in approved_dates],
            "order_delivered_carrier_date": [(d - timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S") for d in delivered_dates],
            "order_delivered_customer_date": [d.strftime("%Y-%m-%d %H:%M:%S") for d in delivered_dates],
            "order_estimated_delivery_date": [d.strftime("%Y-%m-%d %H:%M:%S") for d in estimated_dates],
        }
    )
    orders_df.to_csv(raw_dir / OLIST_FILES["orders"], index=False)

    # 7. Order Items
    items_list = []
    for o_id in order_ids:
        n_items = np.random.choice([1, 2, 3], p=[0.85, 0.10, 0.05])
        s_id = np.random.choice(seller_ids)
        for idx in range(1, n_items + 1):
            p_id = np.random.choice(product_ids)
            price = round(float(np.random.exponential(100.0) + 15.0), 2)
            freight = round(float(np.random.exponential(20.0) + 10.0), 2)
            items_list.append(
                {
                    "order_id": o_id,
                    "order_item_id": idx,
                    "product_id": p_id,
                    "seller_id": s_id,
                    "shipping_limit_date": (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S"),
                    "price": price,
                    "freight_value": freight,
                }
            )
    items_df = pd.DataFrame(items_list)
    items_df.to_csv(raw_dir / OLIST_FILES["items"], index=False)

    # 8. Order Payments
    payments_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "payment_sequential": 1,
            "payment_type": np.random.choice(["credit_card", "boleto", "voucher", "debit_card"], num_orders, p=[0.75, 0.18, 0.05, 0.02]),
            "payment_installments": np.random.randint(1, 10, num_orders),
            "payment_value": np.random.uniform(30, 500, num_orders).round(2),
        }
    )
    payments_df.to_csv(raw_dir / OLIST_FILES["payments"], index=False)

    # 9. Order Reviews (Score correlated with delivery delay)
    delays = (pd.to_datetime(orders_df["order_delivered_customer_date"]) - pd.to_datetime(orders_df["order_estimated_delivery_date"])).dt.total_seconds() / (24 * 3600)
    review_scores = []
    for delay in delays:
        if delay > 5:
            score = np.random.choice([1, 2, 3], p=[0.6, 0.3, 0.1])
        elif delay > 0:
            score = np.random.choice([1, 2, 3, 4], p=[0.2, 0.3, 0.3, 0.2])
        else:
            score = np.random.choice([4, 5], p=[0.2, 0.8])
        review_scores.append(score)

    reviews_df = pd.DataFrame(
        {
            "review_id": [f"rev_{i:06d}" for i in range(num_orders)],
            "order_id": order_ids,
            "review_score": review_scores,
            "review_comment_title": "",
            "review_comment_message": "",
            "review_creation_date": orders_df["order_delivered_customer_date"],
            "review_answer_timestamp": orders_df["order_delivered_customer_date"],
        }
    )
    reviews_df.to_csv(raw_dir / OLIST_FILES["reviews"], index=False)

    print("Synthetic Olist dataset generation completed!")


if __name__ == "__main__":
    generate_synthetic_olist_data()
