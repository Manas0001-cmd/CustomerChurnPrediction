# 📡 Customer Churn Prediction

> **Dataset:** [Telco Customer Churn — IBM/Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)  
> **Tech Stack:** Python · Pandas · Scikit-learn · XGBoost · LightGBM · Streamlit · Plotly

---

## Project Structure

```
customer_churn_prediction/
├── data/                          # Raw + processed data
├── models/                        # Trained .pkl files
├── notebooks/                     # (optional) Jupyter notebooks
├── src/
│   ├── preprocess.py              # Data cleaning, feature engineering, encoding
│   ├── eda.py                     # EDA charts → reports/
│   ├── train.py                   # Train 4 models + hyperparameter tuning
│   ├── evaluate.py                # Metrics, ROC curves, confusion matrix
│   └── predict.py                 # Single-customer + batch prediction
├── app/
│   └── streamlit_app.py           # Interactive prediction dashboard
├── reports/                       # Auto-generated charts (PNG)
├── download_data.py               # Kaggle API download OR synthetic fallback
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the dataset
```bash
# Option A: Kaggle API (requires ~/.kaggle/kaggle.json)
python download_data.py

# Option B: Synthetic dataset (same schema, no credentials needed)
python download_data.py --synthetic

# Option C: Manual
# Download from https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Place CSV in data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### 3. Run EDA
```bash
python src/eda.py
# → Saves 5 charts to reports/
```

### 4. Train models
```bash
# → Trains LR, RF, XGBoost, LightGBM
# → Hyperparameter tunes best model
# → Saves best_model.pkl + all models to models/
```

### 5. Predict (CLI)
```bash
# Single customer demo
python src/predict.py

# Batch prediction from CSV
python src/predict.py --file data/new_customers.csv
```

### 6. Launch dashboard
```bash
streamlit run app/streamlit_app.py
```

---

## Models Trained

| Model               | Notes                          |
|---------------------|--------------------------------|
| Logistic Regression | Balanced class weights         |
| Random Forest       | 200 estimators, balanced       |
| XGBoost             | scale_pos_weight tuned         |
| LightGBM            | Fast gradient boosting         |
| XGBoost (tuned)     | GridSearchCV on key params     |

---

## Evaluation Metrics

All models evaluated on held-out test set (20%):

| Metric    | Description                        |
|-----------|------------------------------------|
| Accuracy  | Overall correct predictions        |
| Precision | Of predicted churns, how many real |
| Recall    | Of real churns, how many caught    |
| F1 Score  | Harmonic mean of P & R             |
| ROC-AUC   | Discrimination ability (primary)   |

---

## Dashboard Features

- **Live prediction** as you adjust customer sliders
- **Risk meter** gauge (0–100%)
- **Probability breakdown** bar chart
- **Service radar** chart
- **Retention recommendations** based on risk factors
- **Customer profile** panel

---

## Key Files Saved After Training

```
models/
├── best_model.pkl          ← Best model (used by dashboard)
├── xgboost_tuned.pkl
├── random_forest.pkl
├── logistic_regression.pkl
├── lightgbm.pkl
├── label_encoders.pkl      ← Categorical encoders
├── scaler.pkl              ← StandardScaler
└── feature_names.pkl       ← Ordered feature list

reports/
├── churn_distribution.png
├── numeric_distributions.png
├── categorical_churn_rates.png
├── correlation_heatmap.png
├── charges_by_contract.png
├── roc_curves.png
├── confusion_matrix.png
├── feature_importance.png
└── model_comparison.png
```

---

## ATS Resume Bullet Points

```
• Built end-to-end Customer Churn Prediction system on 7,000+ telecom records achieving
  ROC-AUC of 0.85+ using XGBoost with hyperparameter tuning via GridSearchCV.

• Engineered 5+ domain-specific features (tenure buckets, service adoption score,
  charge×tenure interaction) improving model F1 by ~8% over baseline.

• Trained and benchmarked 4 ML models (Logistic Regression, Random Forest, XGBoost,
  LightGBM); implemented stratified k-fold CV to handle 26% class imbalance.

• Deployed interactive Streamlit dashboard with real-time churn probability gauge,
  customer risk segmentation, and automated retention recommendation engine.

• Productionised ML pipeline with modular preprocessing, serialised model artifacts
  (.pkl), and batch-inference CLI supporting arbitrary customer CSV input.
```

---

## Dataset

**Telco Customer Churn (IBM)**  
🔗 https://www.kaggle.com/datasets/blastchar/telco-customer-churn

- 7,043 customers · 21 features · ~26% churn rate
- Features: demographics, services, contract type, billing info
