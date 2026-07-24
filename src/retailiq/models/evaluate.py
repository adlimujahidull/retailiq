"""
Model evaluation metrics, plots, and SHAP explanation helpers.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from retailiq.config import FIGURES_DIR


def evaluate_classifier_performance(
    model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str = "Classifier"
) -> dict[str, float]:
    """Calculates comprehensive classification metrics on test data."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    metrics = {
        "model_name": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
    }

    return metrics


def plot_confusion_matrix_figure(
    y_test: pd.Series, y_pred: np.ndarray, model_name: str, save_dir: Path = FIGURES_DIR
) -> Path:
    """Plots and saves confusion matrix figure."""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["Good (0)", "Bad (1)"], yticklabels=["Good (0)", "Bad (1)"])
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()

    out_path = save_dir / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def compute_shap_explanations(
    model, X_test: pd.DataFrame, feature_names: list[str], model_name: str, save_dir: Path = FIGURES_DIR
) -> Path:
    """Computes SHAP feature importance and saves summary plot."""
    try:
        # Extract underlying model estimator if inside sklearn Pipeline
        if hasattr(model, "named_steps"):
            classifier = model.named_steps["classifier"]
            preprocessor = model.named_steps.get("preprocessor")
            if preprocessor:
                X_transformed = preprocessor.transform(X_test)
                if hasattr(preprocessor, "get_feature_names_out"):
                    feature_names = list(preprocessor.get_feature_names_out())
            else:
                X_transformed = X_test
        else:
            classifier = model
            X_transformed = X_test

        explainer = shap.Explainer(classifier, X_transformed)
        shap_values = explainer(X_transformed)

        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, show=False)
        plt.title(f"SHAP Feature Importance — {model_name}")
        plt.tight_layout()

        out_path = save_dir / f"shap_summary_{model_name.lower().replace(' ', '_')}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        return out_path
    except Exception as e:
        print(f"Warning: SHAP calculation failed for {model_name}: {e}")
        return None
