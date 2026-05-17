"""
preprocess.py — Data loading, cleaning, and feature engineering for Telco Churn dataset.
Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

RAW_DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODELS_DIR   = os.path.join(os.path.dirname(__file__), "../models")


def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop customerID — not a feature
    df.drop(columns=["customerID"], inplace=True, errors="ignore")

    # TotalCharges has " " strings — convert to NaN then fill with median
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Target: Yes/No → 1/0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Tenure buckets
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 60, 72],
        labels=["0-1yr", "1-2yr", "2-4yr", "4-5yr", "5+yr"],
    )

    # Monthly × tenure interaction
    df["charges_x_tenure"] = df["MonthlyCharges"] * df["tenure"]

    # Flag: no dependents and no partner → lone customer
    df["is_alone"] = (
        (df["Dependents"] == "No") & (df["Partner"] == "No")
    ).astype(int)

    # Count of add-on services
    service_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["num_services"] = df[service_cols].apply(
        lambda row: (row == "Yes").sum(), axis=1
    )

    return df


def encode_and_scale(df: pd.DataFrame, fit: bool = True):
    """
    Encode categoricals, scale numerics.
    Returns (X, y, feature_names).
    When fit=True  → fits and saves encoders/scaler.
    When fit=False → loads saved encoders/scaler (for inference).
    """
    df = df.copy()
    target = "Churn"
    y = df[target].values
    df.drop(columns=[target], inplace=True)

    # Separate numeric / categorical
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()

    os.makedirs(MODELS_DIR, exist_ok=True)

    if fit:
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        joblib.dump(encoders, os.path.join(MODELS_DIR, "label_encoders.pkl"))

        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
        joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    else:
        encoders = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
        for col in cat_cols:
            if col in encoders:
                le = encoders[col]
                df[col] = df[col].astype(str).map(
                    lambda x, le=le: le.transform([x])[0]
                    if x in le.classes_ else -1
                )
        scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        df[num_cols] = scaler.transform(df[num_cols])

    return df.values, y, df.columns.tolist()


def get_preprocessed_splits(test_size: float = 0.2, random_state: int = 42):
    """Full pipeline: load → clean → engineer → encode → split."""
    df = load_data()
    df = clean_data(df)
    df = feature_engineer(df)
    X, y, feature_names = encode_and_scale(df, fit=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, features = get_preprocessed_splits()
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"Churn rate (train): {y_train.mean():.2%}")
    print(f"Features ({len(features)}): {features}")
