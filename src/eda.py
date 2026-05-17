"""
eda.py — Exploratory Data Analysis: distributions, churn rates, correlation heatmap.
Run: python src/eda.py
Charts saved to reports/
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import load_data, clean_data, feature_engineer

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "../reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
PALETTE = {"No": "#457B9D", "Yes": "#E63946", 0: "#457B9D", 1: "#E63946"}


def plot_churn_distribution(df):
    counts = df["Churn"].map({1: "Churn", 0: "Stay"}).value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].pie(counts, labels=counts.index, autopct="%1.1f%%",
                colors=["#457B9D", "#E63946"], startangle=90)
    axes[0].set_title("Churn Distribution")

    sns.countplot(x=df["Churn"].map({1: "Churn", 0: "Stay"}),
                  ax=axes[1], palette={"Stay": "#457B9D", "Churn": "#E63946"})
    axes[1].set_title("Churn Counts")
    axes[1].set_xlabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "churn_distribution.png"), dpi=150)
    plt.close()
    print("✅ churn_distribution.png")


def plot_numeric_distributions(df):
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, num_cols):
        for label, color in [(0, "#457B9D"), (1, "#E63946")]:
            subset = df[df["Churn"] == label][col]
            ax.hist(subset, bins=30, alpha=0.6, color=color,
                    label="Stay" if label == 0 else "Churn", density=True)
        ax.set_title(col)
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "numeric_distributions.png"), dpi=150)
    plt.close()
    print("✅ numeric_distributions.png")


def plot_categorical_churn_rates(df):
    cat_cols = ["Contract", "InternetService", "PaymentMethod",
                "TechSupport", "OnlineSecurity", "tenure_group"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for ax, col in zip(axes, cat_cols):
        churn_rate = df.groupby(col)["Churn"].mean().sort_values()
        bars = ax.barh(churn_rate.index, churn_rate.values,
                       color=[("#E63946" if v > 0.3 else "#457B9D")
                               for v in churn_rate.values])
        ax.set_title(f"Churn Rate by {col}")
        ax.set_xlabel("Churn Rate")
        for bar, val in zip(bars, churn_rate.values):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1%}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "categorical_churn_rates.png"), dpi=150)
    plt.close()
    print("✅ categorical_churn_rates.png")


def plot_correlation_heatmap(df):
    # Encode categoricals for correlation
    df_enc = df.copy()
    df_enc["Churn"] = df_enc["Churn"].astype(int)
    for col in df_enc.select_dtypes(include=["object", "category"]).columns:
        df_enc[col] = df_enc[col].astype("category").cat.codes

    corr = df_enc.corr()

    fig, ax = plt.subplots(figsize=(16, 13))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, linewidths=0.5,
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()
    print("✅ correlation_heatmap.png")


def plot_monthly_charges_boxplot(df):
    fig, ax = plt.subplots(figsize=(10, 5))
    df_plot = df.copy()
    df_plot["Churn_Label"] = df_plot["Churn"].map({0: "Stay", 1: "Churn"})
    sns.boxplot(data=df_plot, x="Contract", y="MonthlyCharges",
                hue="Churn_Label",
                palette={"Stay": "#457B9D", "Churn": "#E63946"}, ax=ax)
    ax.set_title("Monthly Charges by Contract & Churn")
    ax.legend(title="Churn")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "charges_by_contract.png"), dpi=150)
    plt.close()
    print("✅ charges_by_contract.png")


def run_eda():
    df = load_data()
    df = clean_data(df)
    df = feature_engineer(df)

    print(f"\nShape: {df.shape}")
    print(f"Churn rate: {df['Churn'].mean():.2%}")
    print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\nData types:\n{df.dtypes.value_counts()}")

    plot_churn_distribution(df)
    plot_numeric_distributions(df)
    plot_categorical_churn_rates(df)
    plot_correlation_heatmap(df)
    plot_monthly_charges_boxplot(df)
    print(f"\n✅ All EDA charts saved to {REPORTS_DIR}/")


if __name__ == "__main__":
    run_eda()
