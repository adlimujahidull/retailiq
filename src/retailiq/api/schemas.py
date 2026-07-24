"""
Pydantic Request and Response schemas for RetailIQ FastAPI endpoints.
"""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., json_schema_extra={"example": "ok"})
    version: str = Field(..., json_schema_extra={"example": "0.1.0"})
    models_loaded: dict[str, bool] = Field(...)


class OrderPredictRequest(BaseModel):
    delivery_days_estimated: float = Field(..., description="Estimated delivery duration in days", json_schema_extra={"example": 15.5})
    approval_hours: float = Field(..., description="Time taken to approve order in hours", json_schema_extra={"example": 2.0})
    num_items: int = Field(1, description="Total number of items in order", json_schema_extra={"example": 1})
    num_unique_products: int = Field(1, description="Number of distinct products", json_schema_extra={"example": 1})
    num_sellers: int = Field(1, description="Number of distinct sellers", json_schema_extra={"example": 1})
    total_price: float = Field(..., description="Total order price in BRL", json_schema_extra={"example": 120.0})
    total_freight: float = Field(..., description="Total freight cost in BRL", json_schema_extra={"example": 18.5})
    total_weight_g: float = Field(..., description="Total package weight in grams", json_schema_extra={"example": 500.0})
    total_volume_cm3: float = Field(..., description="Total package volume in cubic cm", json_schema_extra={"example": 2000.0})
    freight_ratio: float = Field(..., description="Freight ratio relative to total cost", json_schema_extra={"example": 0.13})
    freight_per_weight: float = Field(0.05, description="Freight cost per gram of weight", json_schema_extra={"example": 0.03})
    price_per_item: float = Field(120.0, description="Price per item", json_schema_extra={"example": 120.0})
    product_density_g_cm3: float = Field(0.25, description="Product density in grams per cubic cm", json_schema_extra={"example": 0.25})
    distance_km: float = Field(..., description="Geographic distance between seller and buyer in km", json_schema_extra={"example": 350.0})
    required_velocity_km_day: float = Field(22.5, description="Required velocity in km per day", json_schema_extra={"example": 22.5})
    same_state: int = Field(1, description="1 if seller and buyer are in the same state, else 0", json_schema_extra={"example": 1})
    is_interstate_delivery: int = Field(0, description="1 if interstate delivery, else 0", json_schema_extra={"example": 0})
    seller_bad_review_rate: float = Field(0.128, description="Historical bad review rate of seller", json_schema_extra={"example": 0.12})
    seller_order_count: int = Field(10, description="Total order volume of seller", json_schema_extra={"example": 15})
    category_bad_review_rate: float = Field(0.128, description="Historical bad review rate of product category", json_schema_extra={"example": 0.12})
    route_risk_rate: float = Field(0.128, description="Historical bad review rate of shipping route", json_schema_extra={"example": 0.12})
    customer_state_bad_review_rate: float = Field(0.128, description="Historical bad review rate of customer state", json_schema_extra={"example": 0.12})
    is_peak_season: int = Field(0, description="1 if ordered during peak e-commerce season (Nov-Dec), else 0", json_schema_extra={"example": 0})
    main_category: str = Field("health_beauty", description="Product category name", json_schema_extra={"example": "health_beauty"})
    customer_state: str = Field("SP", description="Customer state code", json_schema_extra={"example": "SP"})


class ReviewRiskResponse(BaseModel):
    is_bad_review_predicted: int = Field(..., description="1 if high risk of bad review, else 0", json_schema_extra={"example": 0})
    bad_review_probability: float = Field(..., description="Probability of receiving bad review (<=2 stars)", json_schema_extra={"example": 0.12})
    risk_level: str = Field(..., description="LOW, MEDIUM, or HIGH risk flag", json_schema_extra={"example": "LOW"})


class DeliveryTimeResponse(BaseModel):
    predicted_delivery_days: float = Field(..., description="Estimated actual delivery duration in days", json_schema_extra={"example": 7.2})


class CustomerSegmentRequest(BaseModel):
    recency: float = Field(..., description="Days since last purchase", json_schema_extra={"example": 25.0})
    frequency: int = Field(..., description="Total order count", json_schema_extra={"example": 2})
    monetary: float = Field(..., description="Total spent in BRL", json_schema_extra={"example": 350.0})


class CustomerSegmentResponse(BaseModel):
    cluster_id: int = Field(..., json_schema_extra={"example": 0})
    segment_name: str = Field(..., json_schema_extra={"example": "High-Value Champions"})


class LLMExplanationRequest(BaseModel):
    prediction_type: str = Field("review_risk", json_schema_extra={"example": "review_risk"})
    bad_review_probability: float = Field(..., json_schema_extra={"example": 0.75})
    order_details: dict = Field(...)


class LLMExplanationResponse(BaseModel):
    explanation: str = Field(...)
    recommended_action: str = Field(...)
