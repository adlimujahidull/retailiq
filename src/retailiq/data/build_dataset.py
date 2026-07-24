"""
Build dataset script to process raw Olist CSVs into parquet feature stores in data/processed/.
"""

import sys

from retailiq.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from retailiq.data.download_olist import ensure_olist_dataset
from retailiq.data.features import build_order_features, build_rfm_features
from retailiq.data.load import load_all_raw_data


def main():
    print("=== Step 1: Checking Raw Olist Dataset ===")
    dataset_ready = ensure_olist_dataset(raw_dir=RAW_DATA_DIR)
    if not dataset_ready:
        print("Error: Could not locate or download raw Olist dataset.")
        sys.exit(1)

    print("=== Step 2: Ingesting Raw Tables ===")
    tables = load_all_raw_data(raw_dir=RAW_DATA_DIR)
    print(f"Loaded {len(tables)} raw relational tables successfully.")

    print("=== Step 3: Engineering Order-Level Features ===")
    order_features_df = build_order_features(tables)
    print(f"Engineered order features dataset: {order_features_df.shape[0]} rows, {order_features_df.shape[1]} columns.")

    order_output_path = PROCESSED_DATA_DIR / "features.parquet"
    order_features_df.to_parquet(order_output_path, index=False)
    print(f"Saved order features to: {order_output_path}")

    print("=== Step 4: Engineering RFM Customer Features ===")
    rfm_df = build_rfm_features(tables)
    print(f"Engineered RFM customer dataset: {rfm_df.shape[0]} rows, {rfm_df.shape[1]} columns.")

    rfm_output_path = PROCESSED_DATA_DIR / "rfm_features.parquet"
    rfm_df.to_parquet(rfm_output_path, index=False)
    print(f"Saved RFM features to: {rfm_output_path}")

    print("=== Data Pipeline Build Complete! ===")


if __name__ == "__main__":
    main()
