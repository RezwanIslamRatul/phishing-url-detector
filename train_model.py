"""
train_model.py
--------------
Trains, evaluates, and saves the Phishing URL Detection model.

Model choice: Random Forest Classifier
Why Random Forest?
  - Handles non-linear feature relationships well
  - Robust to outliers and noisy features
  - Provides built-in feature importance
  - Less prone to overfitting than a single Decision Tree
  - Interpretable — can explain why a URL is flagged

Author: [Your Name]
Project: Phishing URL Detector
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    f1_score, accuracy_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))
from feature_extractor import extract_features, get_feature_names


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(__file__))
DATA_PATH    = os.path.join(BASE_DIR, "data", "phishing_dataset.csv")
MODEL_PATH   = os.path.join(BASE_DIR, "src", "phishing_model.pkl")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    "bg":       "#0d1117",
    "surface":  "#161b22",
    "accent":   "#00ff88",
    "danger":   "#ff4444",
    "text":     "#e6edf3",
    "subtext":  "#8b949e",
    "blue":     "#58a6ff",
}


def set_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["surface"],
        "axes.edgecolor":    PALETTE["subtext"],
        "axes.labelcolor":   PALETTE["text"],
        "xtick.color":       PALETTE["subtext"],
        "ytick.color":       PALETTE["subtext"],
        "text.color":        PALETTE["text"],
        "grid.color":        "#21262d",
        "grid.linestyle":    "--",
        "grid.alpha":        0.6,
        "font.family":       "monospace",
    })


# ── 1. Load & feature-engineer data ──────────────────────────────────────────
def load_data():
    print("[1/6] Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"      {len(df):,} URLs loaded | "
          f"Legit: {(df.label==0).sum():,} | "
          f"Phishing: {(df.label==1).sum():,}")

    print("[2/6] Extracting features...")
    feature_dicts = df["url"].apply(extract_features)
    X = pd.DataFrame(list(feature_dicts), columns=get_feature_names())
    y = df["label"].values
    print(f"      {X.shape[1]} features extracted from {X.shape[0]:,} URLs")
    return X, y, df


# ── 2. Train / test split ─────────────────────────────────────────────────────
def split_data(X, y):
    print("[3/6] Splitting data (80% train / 20% test, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train):,} | Test: {len(X_test):,}")
    return X_train, X_test, y_train, y_test


# ── 3. Train models & compare ─────────────────────────────────────────────────
def train_and_compare(X_train, y_train):
    print("[4/6] Training & comparing models...")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(
                                    n_estimators=200,
                                    max_depth=None,
                                    min_samples_split=5,
                                    min_samples_leaf=2,
                                    random_state=42,
                                    n_jobs=-1
                                ),
        "Gradient Boosting":   GradientBoostingClassifier(
                                    n_estimators=100,
                                    learning_rate=0.1,
                                    max_depth=5,
                                    random_state=42
                                ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in models.items():
        # Logistic Regression needs scaling
        if name == "Logistic Regression":
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", model)])
        else:
            pipe = Pipeline([("clf", model)])

        scores = cross_val_score(pipe, X_train, y_train,
                                 cv=cv, scoring="f1", n_jobs=-1)
        results[name] = {
            "model": pipe,
            "cv_f1_mean": scores.mean(),
            "cv_f1_std":  scores.std(),
        }
        print(f"      {name:25s} → CV F1: {scores.mean():.4f} ± {scores.std():.4f}")

    best_name = max(results, key=lambda k: results[k]["cv_f1_mean"])
    print(f"\n      ✓ Best model: {best_name}")
    return results, best_name


# ── 4. Final evaluation ───────────────────────────────────────────────────────
def evaluate(results, best_name, X_train, X_test, y_train, y_test):
    print("[5/6] Evaluating best model on held-out test set...")

    best_pipe = results[best_name]["model"]
    best_pipe.fit(X_train, y_train)

    y_pred  = best_pipe.predict(X_test)
    y_proba = best_pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\n      Accuracy : {acc:.4f}")
    print(f"      F1 Score : {f1:.4f}")
    print(f"      ROC-AUC  : {auc:.4f}")
    print("\n" + classification_report(y_test, y_pred,
                                       target_names=["Legitimate", "Phishing"]))

    # Save metrics to JSON
    metrics = {
        "accuracy": round(acc, 4),
        "f1_score": round(f1, 4),
        "roc_auc":  round(auc, 4),
        "best_model": best_name,
        "model_comparison": {
            k: {
                "cv_f1_mean": round(v["cv_f1_mean"], 4),
                "cv_f1_std":  round(v["cv_f1_std"], 4)
            }
            for k, v in results.items()
        }
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return best_pipe, y_pred, y_proba, metrics


# ── 5. Generate visualisations ────────────────────────────────────────────────
def generate_plots(best_pipe, best_name, results,
                   X_test, y_test, y_pred, y_proba,
                   feature_names):
    print("[6/6] Generating visualisations...")
    set_dark_style()

    # ── Figure 1: Confusion Matrix ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Greens",
        xticklabels=["Legitimate", "Phishing"],
        yticklabels=["Legitimate", "Phishing"],
        ax=ax, linewidths=2, linecolor=PALETTE["bg"],
        annot_kws={"size": 18, "weight": "bold", "color": PALETTE["bg"]}
    )
    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=12)
    ax.set_ylabel("True Label", fontsize=13, labelpad=12)
    ax.set_title("Confusion Matrix", fontsize=16, pad=18,
                 color=PALETTE["accent"], fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    # ── Figure 2: ROC Curve ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_val = roc_auc_score(y_test, y_proba)
    ax.plot(fpr, tpr, color=PALETTE["accent"], lw=2.5,
            label=f"ROC curve (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["subtext"],
            lw=1.5, label="Random classifier")
    ax.fill_between(fpr, tpr, alpha=0.12, color=PALETTE["accent"])
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curve", fontsize=16, pad=18,
                 color=PALETTE["accent"], fontweight="bold")
    ax.legend(fontsize=11, facecolor=PALETTE["surface"],
              labelcolor=PALETTE["text"], edgecolor=PALETTE["subtext"])
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    # ── Figure 3: Feature Importance ─────────────────────────────────────
    clf = best_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        indices = np.argsort(importances)[::-1]
        top_n = 15

        fig, ax = plt.subplots(figsize=(10, 7))
        fig.patch.set_facecolor(PALETTE["bg"])
        colors = [PALETTE["accent"] if importances[i] > np.median(importances)
                  else PALETTE["blue"] for i in indices[:top_n]]
        bars = ax.barh(
            range(top_n),
            importances[indices[:top_n]][::-1],
            color=colors[::-1], edgecolor="none", height=0.7
        )
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(
            [feature_names[i] for i in indices[:top_n]][::-1], fontsize=11
        )
        ax.set_xlabel("Feature Importance (Gini)", fontsize=13)
        ax.set_title("Top 15 Feature Importances", fontsize=16, pad=18,
                     color=PALETTE["accent"], fontweight="bold")
        ax.grid(True, axis="x")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

    # ── Figure 4: Model Comparison Bar Chart ──────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    model_names = list(results.keys())
    means = [results[m]["cv_f1_mean"] for m in model_names]
    stds  = [results[m]["cv_f1_std"]  for m in model_names]
    bar_colors = [PALETTE["accent"] if m == best_name
                  else PALETTE["blue"] for m in model_names]
    bars = ax.bar(model_names, means, yerr=stds, capsize=6,
                  color=bar_colors, edgecolor="none",
                  error_kw={"ecolor": PALETTE["subtext"], "lw": 2})
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.003,
                f"{val:.4f}", ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=PALETTE["text"])
    ax.set_ylim(min(means) - 0.05, 1.02)
    ax.set_ylabel("Cross-Validated F1 Score", fontsize=13)
    ax.set_title("Model Comparison (5-Fold CV)", fontsize=16, pad=18,
                 color=PALETTE["accent"], fontweight="bold")
    ax.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    print(f"      ✓ 4 plots saved to results/")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*55)
    print("  PHISHING URL DETECTOR — Model Training Pipeline")
    print("="*55 + "\n")

    X, y, df         = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results, best_name               = train_and_compare(X_train, y_train)
    best_pipe, y_pred, y_proba, metrics = evaluate(
        results, best_name, X_train, X_test, y_train, y_test
    )
    generate_plots(
        best_pipe, best_name, results,
        X_test, y_test, y_pred, y_proba,
        get_feature_names()
    )

    # ── Save model ────────────────────────────────────────────────────────
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"\n      ✓ Model saved → {MODEL_PATH}")
    print(f"\n{'='*55}")
    print(f"  Training complete!")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  F1 Score : {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
