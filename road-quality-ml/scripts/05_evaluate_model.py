"""
Script 05: Evaluate Model & Generate Metrics
============================================
Loads the trained sklearn models (LightGBM/XGBoost/LogisticRegression),
runs predictions on test data, generates evaluation charts:
  - Classification report (per class)
  - Confusion matrix
  - Quality distribution by city

Run: python scripts/05_evaluate_model.py
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, accuracy_score
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR    = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR   = os.path.join(BASE_DIR, "outputs")

LABEL_ORDER   = ["Good", "Fair", "Poor"]
FEATURE_COLS  = [
    "highway_rank", "lanes_filled", "width_estimated",
    "road_length_m", "maxspeed_kmh",
    "smoothness_score", "has_smoothness_tag",
    "is_oneway", "has_streetlight", "is_bridge", "is_tunnel",
    "highway_type", "city",
]


def load_models_and_data():
    test_path = os.path.join(PROCESSED_DIR, "test_data.csv")
    if not os.path.exists(test_path):
        print(f"❌ Test data not found: {test_path}")
        print("   Run 04_train_model.py first!")
        return None, None

    test_df = pd.read_csv(test_path)
    le_path = os.path.join(MODELS_DIR, "label_encoder.pkl")
    le_target = joblib.load(le_path) if os.path.exists(le_path) else None

    models = {}
    for model_name in ["lightgbm", "xgboost", "logisticregression"]:
        path = os.path.join(MODELS_DIR, f"{model_name}_model.pkl")
        if os.path.exists(path):
            models[model_name.capitalize()] = joblib.load(path)
            print(f"  ✅ Loaded: {model_name}_model.pkl", flush=True)
        else:
            print(f"  ⚠️  Not found: {model_name}_model.pkl", flush=True)

    return models, test_df, le_target


def get_predictions(models, test_df, le_target):
    # Prepare X, y
    available = [c for c in FEATURE_COLS if c in test_df.columns]
    X_test    = test_df[available].values
    y_true    = test_df["road_quality"].values if "road_quality" in test_df.columns else None

    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

    results = {}
    for name, model in models.items():
        Xte = scaler.transform(X_test) if (name == "Logisticregression" and scaler) else X_test
        y_pred_enc = model.predict(Xte)

        # Decode: model output is numeric (0,1,2) — decode back to Good/Fair/Poor
        if le_target is not None:
            try:
                y_pred = le_target.inverse_transform(y_pred_enc)
            except Exception:
                y_pred = y_pred_enc
        else:
            y_pred = y_pred_enc

        results[name] = y_pred

    return results, y_true, X_test


def plot_confusion_matrix(y_true, y_pred, model_name, out_dir):
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER,
        linewidths=0.5, linecolor="gray",
        annot_kws={"size": 14, "weight": "bold"}
    )
    plt.title(f"Confusion Matrix — {model_name}\n(European Road Quality)",
              fontsize=14, fontweight="bold", pad=15)
    plt.ylabel("Actual Quality", fontsize=12)
    plt.xlabel("Predicted Quality", fontsize=12)
    plt.tight_layout()

    out = os.path.join(out_dir, "confusion_matrix.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Confusion matrix → {out}")


def plot_feature_importance(out_dir):
    imp_path = os.path.join(out_dir, "feature_importance.csv")
    if not os.path.exists(imp_path):
        print("  ⚠️  Feature importance CSV not found, skipping.")
        return

    df = pd.read_csv(imp_path)
    if "feature" not in df.columns:
        return
    df = df.sort_values("importance", ascending=True).tail(12)

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(
        df["feature"], df["importance"],
        color=plt.cm.viridis(np.linspace(0.3, 0.9, len(df)))
    )
    ax.set_xlabel("Feature Importance Score (LightGBM)", fontsize=12)
    ax.set_title("Top Features — Road Quality Prediction\n(Berlin · Amsterdam · Vienna)",
                 fontsize=13, fontweight="bold")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    plt.tight_layout()

    out = os.path.join(out_dir, "feature_importance.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Feature importance → {out}")


def plot_quality_by_city(test_df, y_pred, out_dir):
    if "city" not in test_df.columns:
        return

    df = test_df.copy()
    df["predicted_quality"] = y_pred

    city_qual = (
        df.groupby(["city", "predicted_quality"])
          .size().unstack(fill_value=0)
    )
    city_qual_pct = city_qual.div(city_qual.sum(axis=1), axis=0) * 100

    colors = {"Good": "#27ae60", "Fair": "#f39c12", "Poor": "#e74c3c"}
    cols   = [c for c in ["Good", "Fair", "Poor"] if c in city_qual_pct.columns]

    fig, ax = plt.subplots(figsize=(10, 6))
    city_qual_pct[cols].plot(
        kind="bar", ax=ax, stacked=True,
        color=[colors.get(c, "gray") for c in cols],
        edgecolor="white", linewidth=0.5
    )
    ax.set_title("Predicted Road Quality Distribution by City\n(Berlin · Amsterdam · Vienna)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("City", fontsize=11)
    ax.set_ylabel("Percentage of Roads (%)", fontsize=11)
    ax.legend(title="Quality", loc="upper right")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=10)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    plt.tight_layout()

    out = os.path.join(out_dir, "quality_by_city.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Quality by city → {out}")


def main():
    print("\n📊 European Road Quality — Model Evaluation")
    print("="*55)
    print("Loading models and test data...", flush=True)

    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    models, test_df, le_target = load_models_and_data()
    if not models:
        return

    all_preds, y_true, X_test = get_predictions(models, test_df, le_target)

    # ── Print metrics for each model ──────────────────────────────────────
    best_model_name = None
    best_f1 = 0

    for name, y_pred in all_preds.items():
        if y_true is None:
            continue
        acc = accuracy_score(y_true, y_pred)
        f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)

        print(f"\n{'='*55}")
        print(f"Model: {name}")
        print(f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
        print(f"  F1 (macro): {f1:.4f}")
        print(classification_report(y_true, y_pred, target_names=LABEL_ORDER, zero_division=0))

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

    if y_true is not None and best_model_name:
        best_preds = all_preds[best_model_name]
        print(f"\n🏆 Best model: {best_model_name} (F1={best_f1:.4f})")

        # Save classification report
        report = classification_report(
            y_true, best_preds, target_names=LABEL_ORDER,
            output_dict=True, zero_division=0
        )
        pd.DataFrame(report).T.to_csv(
            os.path.join(OUTPUTS_DIR, "classification_report.csv")
        )

        print("\n🎨 Generating charts...", flush=True)
        plot_confusion_matrix(y_true, best_preds, best_model_name, OUTPUTS_DIR)
        plot_feature_importance(OUTPUTS_DIR)
        plot_quality_by_city(test_df, best_preds, OUTPUTS_DIR)

    print(f"\n✅ Evaluation complete! Outputs → {OUTPUTS_DIR}")
    print(f"   Run Step 6 next:")
    print(f"   python scripts/06_predict_and_map.py --city Berlin")


if __name__ == "__main__":
    main()
