"""
predict.py — Predict churn for a single customer dict or CSV batch.
Usage:
  python src/predict.py                     # demo with sample customer
  python src/predict.py --file data/new.csv # batch prediction
"""

import os, sys, argparse, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import joblib

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../models")

# ── Retention recommendation logic ──────────────────────────────────────────

RETENTION_TIPS = {
    "Contract": {
        "Month-to-month": "💡 Offer a discounted annual/two-year contract to lock in retention.",
    },
    "InternetService": {
        "Fiber optic": "💡 Fiber customers churn more—consider loyalty speed upgrades.",
    },
    "TechSupport": {
        "No": "💡 Bundle free 3-month TechSupport to add stickiness.",
    },
    "OnlineSecurity": {
        "No": "💡 Offer a free OnlineSecurity trial to increase perceived value.",
    },
    "PaperlessBilling": {
        "Yes": "💡 Confirm billing preferences and resolve any billing friction.",
    },
    "tenure_low": "💡 New customer (<12 months): assign a dedicated onboarding agent.",
    "high_charges": "💡 High monthly charges: offer a loyalty discount or bundle deal.",
    "is_alone": "💡 Single customer with no dependents: target with premium single plans.",
}


def get_retention_suggestions(customer: dict, prob: float) -> list[str]:
    tips = []
    if prob < 0.4:
        return ["✅ Customer is low-risk. Maintain engagement with occasional check-ins."]

    if customer.get("Contract") == "Month-to-month":
        tips.append(RETENTION_TIPS["Contract"]["Month-to-month"])
    if customer.get("InternetService") == "Fiber optic":
        tips.append(RETENTION_TIPS["InternetService"]["Fiber optic"])
    if customer.get("TechSupport") == "No":
        tips.append(RETENTION_TIPS["TechSupport"]["No"])
    if customer.get("OnlineSecurity") == "No":
        tips.append(RETENTION_TIPS["OnlineSecurity"]["No"])
    if customer.get("PaperlessBilling") == "Yes":
        tips.append(RETENTION_TIPS["PaperlessBilling"]["Yes"])
    if customer.get("tenure", 99) < 12:
        tips.append(RETENTION_TIPS["tenure_low"])
    if customer.get("MonthlyCharges", 0) > 70:
        tips.append(RETENTION_TIPS["high_charges"])
    if customer.get("is_alone") == 1:
        tips.append(RETENTION_TIPS["is_alone"])

    if not tips:
        tips.append("💡 Consider a personalised outreach call to understand pain points.")
    return tips


# ── Core prediction ──────────────────────────────────────────────────────────

def load_artifacts():
    model         = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    encoders      = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
    scaler        = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
    return model, encoders, scaler, feature_names


def preprocess_single(customer: dict, encoders, scaler, feature_names):
    """Transform a raw customer dict into a model-ready array."""
    from preprocess import feature_engineer, clean_data
    import pandas as pd

    df = pd.DataFrame([customer])

    # Ensure TotalCharges is numeric
    df["TotalCharges"] = pd.to_numeric(df.get("TotalCharges", 0), errors="coerce").fillna(0)

    # Feature engineering
    df = feature_engineer(df)

    # Drop target if present
    df.drop(columns=["Churn", "customerID"], inplace=True, errors="ignore")

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()

    for col in cat_cols:
        if col in encoders:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda x, le=le: le.transform([x])[0]
                if x in le.classes_ else -1
            )

    df[num_cols] = scaler.transform(df[num_cols])

    # Align columns to training feature order
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_names]

    return df.values


def predict_customer(customer: dict) -> dict:
    model, encoders, scaler, feature_names = load_artifacts()
    X = preprocess_single(customer, encoders, scaler, feature_names)
    prob      = float(model.predict_proba(X)[0][1])
    label     = "CHURN" if prob >= 0.5 else "STAY"
    risk_band = (
        "🔴 HIGH"   if prob >= 0.7 else
        "🟡 MEDIUM" if prob >= 0.4 else
        "🟢 LOW"
    )
    suggestions = get_retention_suggestions(customer, prob)

    return {
        "prediction":   label,
        "churn_prob":   f"{prob:.2%}",
        "risk":         risk_band,
        "suggestions":  suggestions,
    }


def predict_batch(csv_path: str) -> pd.DataFrame:
    model, encoders, scaler, feature_names = load_artifacts()
    df_raw = pd.read_csv(csv_path)
    results = []
    for _, row in df_raw.iterrows():
        customer = row.to_dict()
        try:
            res = predict_customer(customer)
        except Exception as e:
            res = {"prediction": "ERROR", "churn_prob": "N/A",
                   "risk": "N/A", "suggestions": [str(e)]}
        results.append(res)

    df_out = df_raw.copy()
    df_out["Prediction"]  = [r["prediction"]  for r in results]
    df_out["Churn_Prob"]  = [r["churn_prob"]   for r in results]
    df_out["Risk_Band"]   = [r["risk"]         for r in results]
    return df_out


# ── CLI ──────────────────────────────────────────────────────────────────────

SAMPLE_CUSTOMER = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "No",
    "Dependents": "No", "tenure": 5, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.50, "TotalCharges": 427.50,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None,
                        help="Path to CSV for batch prediction")
    args = parser.parse_args()

    if args.file:
        print(f"\n📂 Batch prediction: {args.file}")
        df_out = predict_batch(args.file)
        out_path = args.file.replace(".csv", "_predictions.csv")
        df_out.to_csv(out_path, index=False)
        print(df_out[["Prediction", "Churn_Prob", "Risk_Band"]].head())
        print(f"✅ Saved to {out_path}")
    else:
        print("\n📊 Single Customer Prediction")
        print("─" * 40)
        result = predict_customer(SAMPLE_CUSTOMER)
        print(f"  Prediction : {result['prediction']}")
        print(f"  Churn Prob : {result['churn_prob']}")
        print(f"  Risk Band  : {result['risk']}")
        print("\n🛡  Retention Suggestions:")
        for tip in result["suggestions"]:
            print(f"  {tip}")


if __name__ == "__main__":
    main()
