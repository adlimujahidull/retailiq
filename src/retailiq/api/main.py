"""
FastAPI application serving RetailIQ Machine Learning & AI models.
"""

from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from retailiq import __version__
from retailiq.api.schemas import (
    CustomerSegmentRequest,
    CustomerSegmentResponse,
    DeliveryTimeResponse,
    HealthResponse,
    LLMExplanationRequest,
    LLMExplanationResponse,
    OrderPredictRequest,
    ReviewRiskResponse,
)
from retailiq.config import MODELS_DIR
from retailiq.llm.explainer import generate_llm_explanation

# Global model state cache
loaded_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads serialized ML model artifacts on server startup."""
    print("Initializing RetailIQ API server... Loading serialized models.")

    classifier_path = MODELS_DIR / "review_risk_model.joblib"
    if classifier_path.exists():
        loaded_models["classifier"] = joblib.load(classifier_path)
        print("[OK] Classifier model loaded.")
    else:
        print("[WARNING] Classifier model artifact not found.")

    regressor_path = MODELS_DIR / "delivery_time_model.joblib"
    if regressor_path.exists():
        loaded_models["regressor"] = joblib.load(regressor_path)
        print("[OK] Regressor model loaded.")
    else:
        print("[WARNING] Regressor model artifact not found.")

    clustering_path = MODELS_DIR / "customer_segmentation_model.joblib"
    if clustering_path.exists():
        loaded_models["clustering"] = joblib.load(clustering_path)
        print("[OK] Customer segmentation model loaded.")
    else:
        print("[WARNING] Customer segmentation artifact not found.")

    yield
    loaded_models.clear()


app = FastAPI(
    title="RetailIQ ML & AI Platform API",
    description="REST API serving e-commerce review risk, delivery estimation, customer segmentation, and LLM explanations.",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Health check endpoint indicating model loading status."""
    return HealthResponse(
        status="ok",
        version=__version__,
        models_loaded={
            "classifier": "classifier" in loaded_models,
            "regressor": "regressor" in loaded_models,
            "clustering": "clustering" in loaded_models,
        },
    )


@app.post("/predict/review-risk", response_model=ReviewRiskResponse, tags=["Inference"])
def predict_review_risk(request: OrderPredictRequest):
    """Predicts risk of bad review (<= 2 stars) for an incoming order."""
    if "classifier" not in loaded_models:
        raise HTTPException(status_code=503, detail="Review-risk classifier model artifact not loaded.")

    clf_obj = loaded_models["classifier"]
    if isinstance(clf_obj, dict):
        clf = clf_obj.get("calibrated_model") or clf_obj.get("model")
        thresh = clf_obj.get("optimal_threshold", 0.5)
    else:
        clf = clf_obj
        thresh = 0.5

    input_df = pd.DataFrame([request.model_dump()])

    try:
        proba = float(clf.predict_proba(input_df)[0][1])
        pred = int(proba >= thresh)

        if proba >= 0.6:
            risk = "HIGH"
        elif proba >= 0.3:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        return ReviewRiskResponse(
            is_bad_review_predicted=pred,
            bad_review_probability=round(proba, 4),
            risk_level=risk,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e!s}")


@app.post("/predict/delivery-time", response_model=DeliveryTimeResponse, tags=["Inference"])
def predict_delivery_time(request: OrderPredictRequest):
    """Predicts actual delivery duration in days for an incoming order."""
    if "regressor" not in loaded_models:
        raise HTTPException(status_code=503, detail="Delivery-time regressor model artifact not loaded.")

    reg_obj = loaded_models["regressor"]
    reg = reg_obj["model"] if isinstance(reg_obj, dict) else reg_obj
    input_df = pd.DataFrame([request.model_dump()])

    try:
        predicted_days = float(reg.predict(input_df)[0])
        return DeliveryTimeResponse(predicted_delivery_days=round(max(0.1, predicted_days), 2))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e!s}")


@app.post("/segment/customer", response_model=CustomerSegmentResponse, tags=["Inference"])
def segment_customer(request: CustomerSegmentRequest):
    """Assigns a customer to an RFM business persona cluster."""
    if "clustering" not in loaded_models:
        raise HTTPException(status_code=503, detail="Customer segmentation model artifact not loaded.")

    artifact = loaded_models["clustering"]
    scaler = artifact["scaler"]
    kmeans = artifact["kmeans"]
    persona_map = artifact["persona_map"]

    try:
        rfm_raw = np.array([[request.recency, request.frequency, request.monetary]])
        rfm_log = np.log1p(rfm_raw)
        rfm_scaled = scaler.transform(rfm_log)

        cluster_id = int(kmeans.predict(rfm_scaled)[0])
        segment_name = persona_map.get(cluster_id, "Standard Customer")

        return CustomerSegmentResponse(cluster_id=cluster_id, segment_name=segment_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Segmentation error: {e!s}")


@app.post("/explain", response_model=LLMExplanationResponse, tags=["AI Explainer"])
def explain_prediction(request: LLMExplanationRequest):
    """Generates natural language explanation and recommended actions using LLM."""
    exp, act = generate_llm_explanation(
        prediction_type=request.prediction_type,
        probability=request.bad_review_probability,
        order_details=request.order_details,
    )
    return LLMExplanationResponse(explanation=exp, recommended_action=act)
