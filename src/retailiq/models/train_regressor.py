"""
Training and evaluation script for the Delivery-Time Regression Model.
Predicts actual delivery duration in days.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from retailiq.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR, SEED
from retailiq.models.train_classifier import get_feature_columns, load_dataset


def train_and_evaluate_regressor():
    print("=== Training Delivery-Time Regressor ===")
    df = load_dataset()

    # Drop rows where target is missing or non-finite
    df = df.dropna(subset=["delivery_days_actual"]).copy()
    df = df[np.isfinite(df["delivery_days_actual"])].copy()

    num_cols, cat_cols = get_feature_columns()
    X = df[num_cols + cat_cols]
    y = df["delivery_days_actual"]

    print(f"Dataset shape: {X.shape}, Target mean delivery days: {y.mean():.2f} (std: {y.std():.2f})")

    # Train / Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED
    )

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )

    candidate_models = {
        "Baseline_Mean": DummyRegressor(strategy="mean"),
        "RidgeRegression": Ridge(alpha=1.0, random_state=SEED),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=100, random_state=SEED),
    }

    results = []
    best_model = None
    best_model_name = ""
    best_mae = float("inf")

    for name, reg in candidate_models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", reg)])
        print(f"\nTraining regression model: {name}...")
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        metrics = {"model_name": name, "mae": mae, "rmse": rmse, "r2": r2}
        results.append(metrics)
        print(f"Metrics for {name}: MAE={mae:.3f} days, RMSE={rmse:.3f} days, R2={r2:.4f}")

        if mae < best_mae:
            best_mae = mae
            best_model = pipeline
            best_model_name = name

    print(f"\n[BEST REGRESSOR] Selected: {best_model_name} (MAE = {best_mae:.3f} days)")

    # Plot residual distribution for best model
    y_pred_best = best_model.predict(X_test)
    residuals = y_test - y_pred_best

    plt.figure(figsize=(8, 5))
    sns.histplot(residuals, kde=True, bins=50, color="teal")
    plt.axvline(0, color="red", linestyle="--", linewidth=1.5)
    plt.xlabel("Residuals (Actual - Predicted Days)")
    plt.ylabel("Order Count")
    plt.title(f"Residual Distribution — {best_model_name}")
    plt.tight_layout()

    residual_path = FIGURES_DIR / f"residual_plot_{best_model_name.lower().replace(' ', '_')}.png"
    plt.savefig(residual_path, dpi=300)
    plt.close()
    print(f"Saved residual plot to: {residual_path}")

    # Save best serialized model artifact
    model_output_path = MODELS_DIR / "delivery_time_model.joblib"
    joblib.dump(best_model, model_output_path)
    print(f"Saved best regressor artifact to: {model_output_path}")

    return best_model, results


if __name__ == "__main__":
    train_and_evaluate_regressor()
