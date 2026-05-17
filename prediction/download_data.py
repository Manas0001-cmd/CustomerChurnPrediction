

import os, sys, argparse
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)
OUTPUT   = os.path.join(DATA_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")


def download_kaggle():
    try:
        import kaggle
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            "blastchar/telco-customer-churn",
            path=DATA_DIR, unzip=True
        )
        print(f"✅ Dataset downloaded via Kaggle API → {DATA_DIR}")
        return True
    except Exception as e:
        print(f"⚠️  Kaggle download failed: {e}")
        return False


def generate_synthetic(n: int = 7043, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic Telco dataset with realistic churn patterns.
    Matches original IBM dataset schema exactly.
    """
    rng = np.random.default_rng(seed)
    ids = [f"{''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'), 10).tolist())}" for _ in range(n)]

    gender          = rng.choice(["Male", "Female"], n)
    senior          = rng.choice([0, 1], n, p=[0.84, 0.16])
    partner         = rng.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents      = rng.choice(["Yes", "No"], n, p=[0.30, 0.70])
    tenure          = rng.integers(0, 73, n)
    phone_service   = rng.choice(["Yes", "No"], n, p=[0.90, 0.10])
    multiple_lines  = np.where(
        phone_service == "No", "No phone service",
        rng.choice(["Yes", "No"], n, p=[0.42, 0.58])
    )
    internet        = rng.choice(["Fiber optic", "DSL", "No"], n, p=[0.44, 0.34, 0.22])

    def svc(n, has_internet, p_yes=0.28):
        return np.where(
            has_internet == "No", "No internet service",
            rng.choice(["Yes", "No"], n, p=[p_yes, 1 - p_yes])
        )

    has_inet = internet
    online_security  = svc(n, has_inet)
    online_backup    = svc(n, has_inet, 0.34)
    device_prot      = svc(n, has_inet, 0.34)
    tech_support     = svc(n, has_inet, 0.29)
    streaming_tv     = svc(n, has_inet, 0.38)
    streaming_movies = svc(n, has_inet, 0.39)
    contract        = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24])
    paperless       = rng.choice(["Yes", "No"], n, p=[0.59, 0.41])
    payment         = rng.choice(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )
    monthly_charges = np.round(
        np.where(internet == "No", rng.uniform(18, 30, n),
                 np.where(internet == "DSL", rng.uniform(25, 70, n),
                          rng.uniform(45, 120, n))), 2
    )
    total_charges   = np.round(monthly_charges * tenure + rng.uniform(-5, 5, n), 2)
    total_charges   = np.clip(total_charges, 0, None)

    # Churn probability — mirrors real dataset patterns
    churn_prob = (
        0.05
        + 0.30 * (contract == "Month-to-month").astype(float)
        + 0.12 * (internet == "Fiber optic").astype(float)
        + 0.08 * (tech_support == "No").astype(float)
        + 0.08 * (online_security == "No").astype(float)
        + 0.05 * (paperless == "Yes").astype(float)
        - 0.20 * np.clip(tenure / 72, 0, 1)
        + 0.04 * senior.astype(float)
    )
    churn_prob = np.clip(churn_prob, 0, 1)
    churn = rng.binomial(1, churn_prob).astype(str)
    churn = np.where(churn == "1", "Yes", "No")

    df = pd.DataFrame({
        "customerID": ids, "gender": gender, "SeniorCitizen": senior,
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone_service, "MultipleLines": multiple_lines,
        "InternetService": internet, "OnlineSecurity": online_security,
        "OnlineBackup": online_backup, "DeviceProtection": device_prot,
        "TechSupport": tech_support, "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges.astype(str),
        "Churn": churn,
    })
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true",
                        help="Force synthetic data generation")
    args = parser.parse_args()

    if os.path.exists(OUTPUT):
        print(f"✅ Dataset already exists at {OUTPUT}")
        return

    if not args.synthetic:
        success = download_kaggle()
    else:
        success = False

    if not success:
        print("🔧 Generating synthetic Telco dataset (7,043 customers)...")
        df = generate_synthetic()
        df.to_csv(OUTPUT, index=False)
        churn_rate = (df["Churn"] == "Yes").mean()
        print(f"✅ Synthetic dataset saved → {OUTPUT}")
        print(f"   Shape: {df.shape}   Churn rate: {churn_rate:.2%}")


if __name__ == "__main__":
    main()
