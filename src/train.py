"""
train.py — Train LR, RF, XGBoost, LightGBM + hyperparameter tuning.
Usage: python src/train.py
"""

import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from preprocess import get_preprocessed_splits

MODELS_DIR = os.path.join(os.path.dirname(__file__), "../models")
os.makedirs(MODELS_DIR, exist_ok=True)


def get_base_models():
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            max_depth=10, random_state=42, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            scale_pos_weight=3, eval_metric="logloss",
            random_state=42, verbosity=0
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            class_weight="balanced", random_state=42,
            verbose=-1, n_jobs=-1
        ),
    }


def compute_metrics(model, X_test, y_test):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, y_proba),
    }


def print_table(results):
    header = f"{'Model':<28} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9}"
    sep = "=" * len(header)
    print("\n" + sep + "\n" + header + "\n" + sep)
    for name, m in results.items():
        print(
            f"{name:<28} {m['accuracy']:>9.4f} {m['precision']:>10.4f}"
            f" {m['recall']:>8.4f} {m['f1']:>8.4f} {m['roc_auc']:>9.4f}"
        )
    print(sep)


def hyperparameter_tuning(X_train, y_train):
    print("\n=== Hyperparameter Tuning: XGBoost ===")
    param_grid = {
        "n_estimators": [200, 300],
        "max_depth":    [4, 6],
        "learning_rate":[0.05, 0.1],
        "subsample":    [0.8, 1.0],
    }
    base = XGBClassifier(
        scale_pos_weight=3, eval_metric="logloss",
        random_state=42, verbosity=0
    )
    gs = GridSearchCV(base, param_grid, cv=3, scoring="roc_auc", n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    print(f"  Best params : {gs.best_params_}")
    print(f"  Best ROC-AUC: {gs.best_score_:.4f}")
    return gs.best_estimator_


def generate_charts(models, X_test, y_test, feature_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import roc_curve, confusion_matrix

    REPORTS_DIR = os.path.join(os.path.dirname(__file__), "../reports")
    os.makedirs(REPORTS_DIR, exist_ok=True)
    colors = ["#E63946", "#457B9D", "#2A9D8F", "#E9C46A", "#264653"]

    # ROC curves
    fig, ax = plt.subplots(figsize=(8, 6))
    for (name, model), color in zip(models.items(), colors):
        prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="FPR", ylabel="TPR", title="ROC Curves — All Models")
    ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "roc_curves.png"), dpi=150); plt.close()

    # Confusion matrix
    best_model = list(models.values())[-1]
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"], ax=ax)
    ax.set(ylabel="Actual", xlabel="Predicted", title="Confusion Matrix — Best Model")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "confusion_matrix.png"), dpi=150); plt.close()

    # Feature importance
    rf = models.get("random_forest")
    if rf and hasattr(rf, "feature_importances_"):
        imp = rf.feature_importances_
        idx = np.argsort(imp)[-15:]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh([feature_names[i] for i in idx], imp[idx], color="#457B9D")
        ax.set_title("Top 15 Feature Importances (Random Forest)")
        ax.set_xlabel("Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(REPORTS_DIR, "feature_importance.png"), dpi=150); plt.close()

    # Model comparison
    metrics_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metrics_keys))
    width = 1.0 / (len(models) + 1)
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (name, model) in enumerate(models.items()):
        yp = model.predict(X_test)
        yb = model.predict_proba(X_test)[:, 1]
        vals = [
            accuracy_score(y_test, yp),
            precision_score(y_test, yp, zero_division=0),
            recall_score(y_test, yp, zero_division=0),
            f1_score(y_test, yp, zero_division=0),
            roc_auc_score(y_test, yb),
        ]
        ax.bar(x + i * width, vals, width, label=name,
               color=colors[i % len(colors)], alpha=0.85)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    ax.set_ylim(0, 1.1); ax.set_title("Model Comparison")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "model_comparison.png"), dpi=150); plt.close()

    print(f"✅ Charts saved to {REPORTS_DIR}/")


def main():
    print("🔄 Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, feature_names = get_preprocessed_splits()
    print(f"   Train: {X_train.shape}  Test: {X_test.shape}  Churn: {y_train.mean():.2%}")

    print("\n=== Training Base Models ===")
    base_models = get_base_models()
    trained = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in base_models.items():
        model.fit(X_train, y_train)
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv,
                                 scoring="roc_auc", n_jobs=-1).mean()
        print(f"  {name:<28} CV ROC-AUC: {cv_auc:.4f}")
        trained[name] = model

    print("\n=== Test Set Results ===")
    results = {name: compute_metrics(model, X_test, y_test)
               for name, model in trained.items()}
    print_table(results)

    # Hyperparameter tuning
    best_xgb = hyperparameter_tuning(X_train, y_train)
    trained["xgboost_tuned"] = best_xgb
    results["xgboost_tuned"] = compute_metrics(best_xgb, X_test, y_test)

    print("\n=== Final Results (with tuned model) ===")
    print_table(results)

    # Save all models
    for name, model in trained.items():
        joblib.dump(model, os.path.join(MODELS_DIR, f"{name}.pkl"))

    # Save best by ROC-AUC
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    joblib.dump(trained[best_name], os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(feature_names, os.path.join(MODELS_DIR, "feature_names.pkl"))
    print(f"\n✅ Best model: {best_name}  ROC-AUC={results[best_name]['roc_auc']:.4f}")
    print(f"✅ Models saved to {MODELS_DIR}/")

    generate_charts(trained, X_test, y_test, feature_names)


if __name__ == "__main__":
    main()
