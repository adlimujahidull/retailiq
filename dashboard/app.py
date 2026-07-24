"""
Streamlit Dashboard for RetailIQ Operations & ML Insights.
Supports Single Order Predictions, Batch Order Scoring, Delivery Estimations, Customer Segmentation, and Model Cards.
"""

import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
FIGURES_DIR = Path(__file__).resolve().parent.parent / "reports" / "figures"

st.set_page_config(
    page_title="RetailIQ — E-Commerce ML & AI Platform",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .risk-high {
        background-color: #FEF2F2;
        border-left: 5px solid #EF4444;
        padding: 1rem;
        border-radius: 4px;
    }
    .risk-low {
        background-color: #F0FDF4;
        border-left: 5px solid #22C55E;
        padding: 1rem;
        border-radius: 4px;
    }
    </style>
""",
    unsafe_allow_html=True,
)

st.markdown('<div class="main-header">🛍️ RetailIQ Platform</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">End-to-End Machine Learning & AI Intelligence for E-Commerce Operations</div>',
    unsafe_allow_html=True,
)

# Session State Preset Initialization
if "preset" not in st.session_state:
    st.session_state.preset = "standard"

# Preset selection buttons
p_col1, p_col2, p_col3 = st.columns([1, 1, 4])
if p_col1.button("⚡ Load High-Risk Sample Order"):
    st.session_state.preset = "high_risk"
if p_col2.button("✅ Load Low-Risk Sample Order"):
    st.session_state.preset = "low_risk"

# Default values based on preset
if st.session_state.preset == "high_risk":
    def_price, def_freight, def_dist, def_est, def_app, def_items, def_srisk, def_peak = 280.0, 65.0, 1850.0, 24.0, 12.0, 3, 0.35, 1
elif st.session_state.preset == "low_risk":
    def_price, def_freight, def_dist, def_est, def_app, def_items, def_srisk, def_peak = 110.0, 12.0, 120.0, 7.0, 0.5, 1, 0.05, 0
else:
    def_price, def_freight, def_dist, def_est, def_app, def_items, def_srisk, def_peak = 150.0, 22.5, 450.0, 15.0, 1.5, 1, 0.12, 0

# Navigation Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "⚠️ Single Order Risk Predictor",
        "⚡ Bulk / Batch Order Scoring",
        "🚚 Delivery Time Estimator",
        "🎯 Customer Segmentation",
        "📊 Visual Analytics & Model Cards",
    ]
)

with tab1:
    st.subheader("Predict Order Bad-Review Risk (Classification & AI Explanation)")
    st.write("Fill in incoming order details to assess risk of customer receiving $\\le 2$ star review.")

    col1, col2, col3 = st.columns(3)
    with col1:
        total_price = st.number_input("Total Order Price (BRL)", min_value=1.0, value=def_price, step=10.0)
        total_freight = st.number_input("Total Freight Value (BRL)", min_value=0.0, value=def_freight, step=2.0)
        distance_km = st.slider("Seller-Customer Distance (km)", 5.0, 3000.0, def_dist)

    with col2:
        delivery_days_est = st.number_input("Estimated Delivery Days", min_value=1.0, value=def_est, step=1.0)
        approval_hours = st.number_input("Approval Duration (Hours)", min_value=0.0, value=def_app, step=0.5)
        num_items = st.number_input("Total Item Count", min_value=1, value=def_items, step=1)

    with col3:
        main_category = st.selectbox(
            "Product Category",
            ["health_beauty", "bed_bath_table", "sports_leisure", "computers_accessories", "furniture_decor", "watches_gifts"],
        )
        customer_state = st.selectbox("Customer State", ["SP", "RJ", "MG", "RS", "PR", "BA", "SC"])
        same_state = st.checkbox("Seller & Buyer in Same State?", value=(st.session_state.preset == "low_risk"))
        seller_bad_review_rate = st.slider("Seller Historical Bad Review Rate", 0.0, 1.0, def_srisk)
        is_peak_season = st.checkbox("Ordered During Peak Season (Nov-Dec)?", value=(def_peak == 1))

    freight_ratio = total_freight / (total_price + total_freight + 1e-5)
    freight_per_weight = total_freight / (800.0 + 1.0)
    price_per_item = total_price / float(num_items)
    product_density = 800.0 / (3000.0 + 1.0)

    if st.button("🔍 Predict Order Risk & Generate AI Insights", type="primary"):
        order_payload = {
            "delivery_days_estimated": float(delivery_days_est),
            "approval_hours": float(approval_hours),
            "num_items": int(num_items),
            "num_unique_products": int(num_items),
            "num_sellers": 1,
            "total_price": float(total_price),
            "total_freight": float(total_freight),
            "total_weight_g": 800.0,
            "total_volume_cm3": 3000.0,
            "freight_ratio": float(freight_ratio),
            "freight_per_weight": float(freight_per_weight),
            "price_per_item": float(price_per_item),
            "product_density_g_cm3": float(product_density),
            "distance_km": float(distance_km),
            "required_velocity_km_day": float(distance_km / (delivery_days_est + 1e-5)),
            "same_state": 1 if same_state else 0,
            "is_interstate_delivery": 0 if same_state else 1,
            "seller_bad_review_rate": float(seller_bad_review_rate),
            "seller_order_count": 15,
            "category_bad_review_rate": 0.128,
            "route_risk_rate": 0.128,
            "customer_state_bad_review_rate": 0.128,
            "is_peak_season": 1 if is_peak_season else 0,
            "main_category": main_category,
            "customer_state": customer_state,
        }

        try:
            res = requests.post(f"{API_URL}/predict/review-risk", json=order_payload, timeout=5)
            if res.status_code == 200:
                data = res.json()
                proba = data["bad_review_probability"]
                risk_level = data["risk_level"]

                st.divider()
                st.markdown("### Risk Analysis Output")

                mcol1, mcol2, mcol3 = st.columns(3)
                mcol1.metric("Bad Review Probability", f"{proba:.1%}")
                mcol2.metric("Risk Flag", risk_level)
                mcol3.metric("Freight Ratio", f"{freight_ratio:.1%}")

                if risk_level == "HIGH":
                    st.markdown(
                        f'<div class="risk-high">⚠️ <b>HIGH RISK DETECTED:</b> Probability of negative review is {proba:.1%}.</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="risk-low">✅ <b>LOW RISK:</b> Order metrics indicate healthy customer satisfaction probability.</div>',
                        unsafe_allow_html=True,
                    )

                # Fetch AI Explanation
                exp_res = requests.post(
                    f"{API_URL}/explain",
                    json={
                        "prediction_type": "review_risk",
                        "bad_review_probability": proba,
                        "order_details": order_payload,
                    },
                    timeout=5,
                )

                if exp_res.status_code == 200:
                    exp_data = exp_res.json()
                    st.subheader("💡 AI Agent Narrative & Recommended CS Action")
                    st.info(f"**Explanation:** {exp_data['explanation']}")
                    st.success(f"**Recommended Action:** {exp_data['recommended_action']}")
            else:
                st.error(f"API Error ({res.status_code}): {res.text}")
        except Exception as e:
            st.error(f"Could not connect to API server at {API_URL}: {e}")

with tab2:
    st.subheader("⚡ Bulk / Batch Order Scoring Engine")
    st.write("Score batch order manifests simultaneously for operations planning.")

    if st.button("🚀 Score 10 Sample Batch Orders"):
        sample_batch = [
            {"order_id": f"ORD-100{i}", "total_price": 50.0 + i * 30, "total_freight": 10.0 + i * 4, "distance_km": 100.0 + i * 150, "delivery_days_estimated": 7.0 + i * 2, "seller_bad_review_rate": 0.05 if i % 2 == 0 else 0.28, "main_category": "health_beauty", "customer_state": "SP"}
            for i in range(1, 11)
        ]

        batch_results = []
        for ord_data in sample_batch:
            payload = {
                "delivery_days_estimated": ord_data["delivery_days_estimated"],
                "approval_hours": 2.0,
                "num_items": 1,
                "num_unique_products": 1,
                "num_sellers": 1,
                "total_price": ord_data["total_price"],
                "total_freight": ord_data["total_freight"],
                "total_weight_g": 500.0,
                "total_volume_cm3": 2000.0,
                "freight_ratio": ord_data["total_freight"] / (ord_data["total_price"] + ord_data["total_freight"]),
                "freight_per_weight": ord_data["total_freight"] / 501.0,
                "price_per_item": ord_data["total_price"],
                "product_density_g_cm3": 0.25,
                "distance_km": ord_data["distance_km"],
                "required_velocity_km_day": ord_data["distance_km"] / ord_data["delivery_days_estimated"],
                "same_state": 1,
                "is_interstate_delivery": 0,
                "seller_bad_review_rate": ord_data["seller_bad_review_rate"],
                "seller_order_count": 20,
                "category_bad_review_rate": 0.128,
                "route_risk_rate": 0.128,
                "customer_state_bad_review_rate": 0.128,
                "is_peak_season": 0,
                "main_category": ord_data["main_category"],
                "customer_state": ord_data["customer_state"],
            }
            try:
                res = requests.post(f"{API_URL}/predict/review-risk", json=payload, timeout=5)
                if res.status_code == 200:
                    rjson = res.json()
                    batch_results.append({
                        "Order ID": ord_data["order_id"],
                        "Price (BRL)": ord_data["total_price"],
                        "Freight (BRL)": ord_data["total_freight"],
                        "Distance (km)": ord_data["distance_km"],
                        "Bad Review Risk": f"{rjson['bad_review_probability']:.1%}",
                        "Risk Flag": rjson["risk_level"],
                    })
            except Exception:
                pass

        if batch_results:
            st.dataframe(pd.DataFrame(batch_results), use_container_width=True)

with tab3:
    st.subheader("Delivery Duration Estimator (Regression)")
    st.write("Predict actual shipping delivery duration in days using logistics & location variables.")

    r_col1, r_col2 = st.columns(2)
    with r_col1:
        r_dist = st.slider("Distance (km)", 5.0, 3000.0, 650.0, key="r_dist")
        r_weight = st.number_input("Package Weight (grams)", min_value=50.0, value=1200.0, step=100.0)
    with r_col2:
        r_est = st.number_input("Carrier Estimated Days", min_value=1.0, value=18.0, step=1.0, key="r_est")
        r_cat = st.selectbox("Product Category ", ["health_beauty", "bed_bath_table", "computers_accessories"], key="r_cat")

    if st.button("🚚 Estimate Delivery Days"):
        reg_payload = {
            "delivery_days_estimated": float(r_est),
            "approval_hours": 2.0,
            "num_items": 1,
            "num_unique_products": 1,
            "num_sellers": 1,
            "total_price": 150.0,
            "total_freight": 25.0,
            "total_weight_g": float(r_weight),
            "total_volume_cm3": 4000.0,
            "freight_ratio": 0.14,
            "freight_per_weight": 25.0 / (float(r_weight) + 1.0),
            "price_per_item": 150.0,
            "product_density_g_cm3": float(r_weight) / 4001.0,
            "distance_km": float(r_dist),
            "required_velocity_km_day": float(r_dist) / float(r_est),
            "same_state": 0,
            "is_interstate_delivery": 1,
            "seller_bad_review_rate": 0.12,
            "seller_order_count": 10,
            "category_bad_review_rate": 0.128,
            "route_risk_rate": 0.128,
            "customer_state_bad_review_rate": 0.128,
            "is_peak_season": 0,
            "main_category": r_cat,
            "customer_state": "RJ",
        }
        try:
            res = requests.post(f"{API_URL}/predict/delivery-time", json=reg_payload, timeout=5)
            if res.status_code == 200:
                days = res.json()["predicted_delivery_days"]
                st.success(f"📦 Predicted Delivery Duration: **{days} Days** (Carrier Estimated: {r_est} Days)")
            else:
                st.error(f"API Error: {res.text}")
        except Exception as e:
            st.error(f"Error connecting to API: {e}")

with tab4:
    st.subheader("RFM Customer Segmentation Engine (K-Means)")

    c_col1, c_col2, c_col3 = st.columns(3)
    recency = c_col1.number_input("Recency (Days since last purchase)", min_value=1, value=45)
    frequency = c_col2.number_input("Frequency (Total Orders)", min_value=1, value=3)
    monetary = c_col3.number_input("Monetary Value (Total BRL Spent)", min_value=10.0, value=450.0)

    if st.button("🎯 Segment Customer"):
        rfm_payload = {"recency": float(recency), "frequency": int(frequency), "monetary": float(monetary)}
        try:
            res = requests.post(f"{API_URL}/segment/customer", json=rfm_payload, timeout=5)
            if res.status_code == 200:
                seg_data = res.json()
                st.balloons()
                st.success(f"Customer Cluster #{seg_data['cluster_id']}: **{seg_data['segment_name']}**")
            else:
                st.error(f"API Error: {res.text}")
        except Exception as e:
            st.error(f"Error connecting to API: {e}")

with tab5:
    st.subheader("Visual Analytics & Model Governance")
    vcol1, vcol2 = st.columns(2)

    cm_img = list(FIGURES_DIR.glob("confusion_matrix_*.png"))
    if cm_img:
        vcol1.image(str(cm_img[0]), caption="Classification Confusion Matrix", use_container_width=True)

    shap_img = list(FIGURES_DIR.glob("shap_summary_*.png"))
    if shap_img:
        vcol2.image(str(shap_img[0]), caption="SHAP Feature Importance Driver Analysis", use_container_width=True)

    vcol3, vcol4 = st.columns(2)
    res_img = list(FIGURES_DIR.glob("residual_plot_*.png"))
    if res_img:
        vcol3.image(str(res_img[0]), caption="Delivery Duration Residual Distribution", use_container_width=True)

    cluster_img = FIGURES_DIR / "cluster_rfm_profiles.png"
    if cluster_img.exists():
        vcol4.image(str(cluster_img), caption="K-Means RFM Segment Profiles", use_container_width=True)
