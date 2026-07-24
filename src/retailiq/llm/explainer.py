"""
LLM Explanation Engine for RetailIQ.
Translates model outputs and feature drivers into natural language explanations and recommendations.
"""

import os
import pandas as pd


def generate_explanation_rule_based(prediction_type: str, probability: float, order_details: dict) -> tuple[str, str]:
    """Fallback template engine providing deterministic, high-quality explanations when LLM API is offline/not configured."""
    if prediction_type == "review_risk":
        dist_km = order_details.get("distance_km", 0)
        est_days = order_details.get("delivery_days_estimated", 0)
        freight_ratio = order_details.get("freight_ratio", 0)

        if probability >= 0.6:
            explanation = (
                f"High risk ({probability:.0%} probability) of customer dissatisfaction. "
                f"Key drivers include long estimated delivery window ({est_days:.1f} days), "
                f"high freight ratio ({freight_ratio:.1%}), and shipping distance ({dist_km:.0f} km)."
            )
            action = (
                "Proactively notify customer with order tracking link and offer a shipping fee discount "
                "or expedited priority processing to prevent negative review."
            )
        elif probability >= 0.3:
            explanation = (
                f"Moderate risk ({probability:.0%} probability) of bad review. "
                f"Shipping distance ({dist_km:.0f} km) or freight cost ratio requires monitoring."
            )
            action = "Ensure seller dispatches item within 24 hours to stay ahead of schedule."
        else:
            explanation = f"Low risk ({probability:.0%} probability). Order metrics are within optimal customer satisfaction parameters."
            action = "Standard automated processing; no manual intervention needed."

    else:
        explanation = f"Prediction completed for {prediction_type}."
        action = "Follow standard operational guidelines."

    return explanation, action


def generate_llm_explanation(prediction_type: str, probability: float, order_details: dict) -> tuple[str, str]:
    """Generates natural language explanation via OpenAI-compatible API or fallback engine."""
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        return generate_explanation_rule_based(prediction_type, probability, order_details)

    try:
        import openai

        client = openai.OpenAI(api_key=api_key)
        prompt = f"""You are an AI e-commerce operations assistant. Explain this ML prediction to an operations manager:
Task: {prediction_type}
Bad Review Probability: {probability:.1%}
Order Input Details: {order_details}

Provide:
1) A brief 2-sentence explanation of why the risk is high/low based on distance, freight, and estimated delivery days.
2) A clear 1-sentence recommended action for the customer service or logistics team.
Format response as:
EXPLANATION: <explanation>
RECOMMENDATION: <action>"""

        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=150,
        )

        content = response.choices[0].message.content.strip()
        explanation = ""
        action = ""

        for line in content.split("\n"):
            if line.startswith("EXPLANATION:"):
                explanation = line.replace("EXPLANATION:", "").strip()
            elif line.startswith("RECOMMENDATION:"):
                action = line.replace("RECOMMENDATION:", "").strip()

        if not explanation:
            explanation = content

        return explanation, action

    except Exception as e:
        print(f"LLM API call failed ({e}). Falling back to template explainer.")
        return generate_explanation_rule_based(prediction_type, probability, order_details)
