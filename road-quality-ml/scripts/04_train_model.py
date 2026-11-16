"""
Script 04: Train Road Quality Models
=====================================
Trains 3 memory-efficient ML models on European road quality data:

  1. LightGBM   — Best for tabular + imbalanced data
  2. XGBoost    — Strong gradient boosting
  3. Logistic Regression — Fast lightweight baseline

All models handle the imbalanced labels (Good/Fair/Poor) using class weights.
Dataset is subsampled to 150K rows to fit within ~1GB RAM.

Run: python scripts/04_train_model.py
"""

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, accuracy_score
)

warnings.filterwarnings("ignore")
print("📦 Loading libraries...", flush=True)

try:
    import lightgbm as lgb
    print("  ✅ LightGBM loaded", flush=True)
except ImportError:
    print("  ❌ LightGBM missing — run: pip install lightgbm")
    sys.exit(1)

try:
    import xgboost as xgb
    print("  ✅ XGBoost loaded", flush=True)
except ImportError:
    print("  ❌ XGBoost missing — run: pip install xgboost")
    sys.exit(1)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR    = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR   = os.path.join(BASE_DIR, "outputs")
INPUT_FILE    = os.path.join(PROCESSED_DIR, "labeled_dataset.csv")

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# ── Config ───────────────────────────────────────────────────────────────────
SUBSAMPLE_SIZE = 150_000   # rows to train on (fits within 1GB RAM)
TARGET_COL     = "road_quality"
LABEL_ORDER    = ["Good", "Fair", "Poor"]

FEATURE_COLS = [
    # ── Road physical properties ──────────────────────────────────────────
    "highway_rank",         # road importance (0-9)
    "lanes_filled",         # lanes (REAL OSM data in Europe ~50-70%)
    "width_estimated",      # road width in meters
    "road_length_m",        # segment length
    "maxspeed_kmh",         # speed limit (REAL in Europe ~70-85%)
    # ── Quality indicators (REAL OSM data in Europe) ──────────────────────
    "smoothness_score",     # 0-5 score from OSM smoothness tag (~10-30%)
    "has_smoothness_tag",   # 1 if smoothness tag exists
    # ── Infrastructure indicators ─────────────────────────────────────────
    "is_oneway",            # directional road
    "has_streetlight",      # lit road (REAL in Europe ~20-40%)
    "is_bridge",            # bridge
    "is_tunnel",            # tunnel
    # ── Categorical (label-encoded) ────────────────────────────────────────
    "highway_type",         # road class
    "city",                 # European city
    # NOTE: surface_quality, surface_type, has_surface_tag are EXCLUDED
    #       surface_quality is used to GENERATE labels → would cause leakage
]
CATEGORICAL_COLS = ["highway_type", "city"]


# ── 1. Load & Prepare Data ───────────────────────────────────────────────────
def load_and_prepare(path: str):
    print(f"\n📂 Loading dataset...", flush=True)
    df = pd.read_csv(path)
    print(f"  Total rows: {len(df):,}", flush=True)

    available = [c for c in FEATURE_COLS if c in df.columns]
    data = df[available + [TARGET_COL]].dropna(subset=[TARGET_COL])

    # Stratified subsample
    if len(data) > SUBSAMPLE_SIZE:
        print(f"  📉 Subsampling to {SUBSAMPLE_SIZE:,} rows (RAM constraint)", flush=True)
        data = (
            data.groupby(TARGET_COL, group_keys=False)
                .apply(lambda x: x.sample(frac=SUBSAMPLE_SIZE / len(data), random_state=42))
                .reset_index(drop=True)
        )

    print(f"\n  Label distribution:", flush=True)
    for label, cnt in data[TARGET_COL].value_counts().items():
        print(f"    {label:5s}: {cnt:,} ({cnt/len(data)*100:.1f}%)", flush=True)

    # Encode categoricals
    le_dict = {}
    for col in CATEGORICAL_COLS:
        if col in data.columns:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            le_dict[col] = le

    # Encode target
    le_target = LabelEncoder()
    le_target.fit(LABEL_ORDER)
    data["label"] = le_target.transform(data[TARGET_COL])

    X_df = data[[c for c in available if c in data.columns]]

    # Fill NaN — smoothness_score is NaN for roads without smoothness tag
    # Tree models handle NaN natively, but LR requires no NaN
    X_df = X_df.fillna(0)

    X = X_df.values
    y = data["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n  Train: {len(X_train):,} | Test: {len(X_test):,}", flush=True)

    return X_train, X_test, y_train, y_test, le_target, [c for c in available if c in data.columns]


# ── 2. Define Models ─────────────────────────────────────────────────────────
def get_models():
    """
    Three memory-efficient models suited for:
    - Tabular geospatial data
    - Imbalanced 3-class classification
    - Low RAM (<= 1GB)
    """
    return {
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=7,
            num_leaves=63,
            class_weight="balanced",   # handles imbalance
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            n_jobs=-1,
            random_state=42,
            eval_metric="mlogloss",
            verbosity=0,
            use_label_encoder=False,
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            C=1.0,
            solver="lbfgs",
            multi_class="multinomial",
            n_jobs=-1,
            random_state=42,
        ),
    }


# ── 3. Train & Evaluate ───────────────────────────────────────────────────────
def train_and_evaluate(models, X_train, X_test, y_train, y_test, le_target, feature_names):
    results   = {}
    label_names = le_target.classes_

    # Scale for Logistic Regression
    scaler  = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print(f"\n{'='*55}", flush=True)
    print(f"🤖 Training Models", flush=True)
    print(f"{'='*55}", flush=True)

    for name, model in models.items():
        print(f"\n▶ Training {name}...", flush=True)

        # Use scaled data for Logistic Regression
        Xtr = X_train_scaled if name == "LogisticRegression" else X_train
        Xte = X_test_scaled  if name == "LogisticRegression" else X_test

        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="macro")

        print(f"  ✅ Accuracy  : {acc:.4f} ({acc*100:.2f}%)", flush=True)
        print(f"  ✅ F1 (macro): {f1:.4f}", flush=True)
        print(f"\n  Per-class report:", flush=True)
        print(classification_report(y_test, y_pred, target_names=label_names), flush=True)

        results[name] = {
            "model":    model,
            "accuracy": acc,
            "f1_macro": f1,
            "y_pred":   y_pred,
        }

        # Save model
        model_path = os.path.join(MODELS_DIR, f"{name.lower()}_model.pkl")
        joblib.dump(model, model_path)
        print(f"  💾 Saved → {model_path}", flush=True)

    # Save scaler (needed for LR inference)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    return results


# ── 4. Leaderboard ───────────────────────────────────────────────────────────
def print_leaderboard(results):
    print(f"\n{'='*55}", flush=True)
    print(f"🏆 MODEL LEADERBOARD", flush=True)
    print(f"{'='*55}", flush=True)

    rows = [(name, r["accuracy"], r["f1_macro"]) for name, r in results.items()]
    rows.sort(key=lambda x: x[2], reverse=True)

    print(f"{'Rank':<5} {'Model':<22} {'Accuracy':>10} {'F1 Macro':>10}", flush=True)
    print("-"*50, flush=True)
    for i, (name, acc, f1) in enumerate(rows, 1):
        trophy = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
        print(f"  {trophy}  {name:<22} {acc:>9.4f}  {f1:>9.4f}", flush=True)

    best_name = rows[0][0]
    print(f"\n✅ Best Model: {best_name} (F1={rows[0][2]:.4f})", flush=True)

    # Save leaderboard CSV
    lb_df = pd.DataFrame(rows, columns=["model", "accuracy", "f1_macro"])
    lb_path = os.path.join(OUTPUTS_DIR, "leaderboard.csv")
    lb_df.to_csv(lb_path, index=False)
    print(f"💾 Leaderboard saved → {lb_path}", flush=True)

    return best_name


# ── 5. Charts ────────────────────────────────────────────────────────────────
def save_charts(results, X_test, y_test, le_target, feature_names):
    label_names = le_target.classes_
    colors = {"Good": "#27ae60", "Fair": "#f39c12", "Poor": "#e74c3c"}

    # ── Confusion Matrix for best model ───────────────────────────────────────
    best_name = max(results, key=lambda k: results[k]["f1_macro"])
    y_pred    = results[best_name]["y_pred"]
    y_true_labels = le_target.inverse_transform(y_test)
    y_pred_labels = le_target.inverse_transform(y_pred)

    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=LABEL_ORDER)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER,
                linewidths=0.5, annot_kws={"size": 13, "weight": "bold"})
    ax.set_title(f"Confusion Matrix — {best_name}\n(European Road Quality)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11)
    plt.tight_layout()
    cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"💾 Confusion matrix → {cm_path}", flush=True)

    # ── Model Comparison Bar Chart ────────────────────────────────────────────
    names = list(results.keys())
    f1s   = [results[n]["f1_macro"] for n in names]
    accs  = [results[n]["accuracy"] for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - 0.2, f1s,  0.35, label="F1 Macro",  color="#3498db", alpha=0.85)
    bars2 = ax.bar(x + 0.2, accs, 0.35, label="Accuracy",  color="#2ecc71", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Comparison — European Road Quality Prediction", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    comp_path = os.path.join(OUTPUTS_DIR, "model_comparison.png")
    plt.savefig(comp_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"💾 Model comparison → {comp_path}", flush=True)

    # ── Feature Importance (LightGBM) ─────────────────────────────────────────
    if "LightGBM" in results:
        lgbm_model = results["LightGBM"]["model"]
        importances = lgbm_model.feature_importances_
        fi_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=True).tail(12)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(fi_df["feature"], fi_df["importance"],
                color=plt.cm.viridis(np.linspace(0.3, 0.9, len(fi_df))))
        ax.set_xlabel("Feature Importance (LightGBM)", fontsize=11)
        ax.set_title("Top Features — Road Quality Prediction\n(Berlin · Amsterdam · Vienna)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        fi_path = os.path.join(OUTPUTS_DIR, "feature_importance.png")
        plt.savefig(fi_path, dpi=150, bbox_inches="tight")
        plt.close()
        fi_df.to_csv(os.path.join(OUTPUTS_DIR, "feature_importance.csv"), index=False)
        print(f"💾 Feature importance → {fi_path}", flush=True)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("\n🌍 European Road Quality — ML Training", flush=True)
    print("="*55, flush=True)
    print("Cities: Berlin | Amsterdam | Vienna", flush=True)
    print("Models: LightGBM | XGBoost | Logistic Regression", flush=True)

    if not os.path.exists(INPUT_FILE):
        print(f"❌ Labeled dataset not found: {INPUT_FILE}")
        print("   Run 03_label_generation.py first!")
        return

    # Load data
    X_train, X_test, y_train, y_test, le_target, feature_names = load_and_prepare(INPUT_FILE)

    # Save splits for evaluation script
    pd.DataFrame(X_train, columns=feature_names).assign(
        road_quality=le_target.inverse_transform(y_train)
    ).to_csv(os.path.join(PROCESSED_DIR, "train_data.csv"), index=False)
    pd.DataFrame(X_test, columns=feature_names).assign(
        road_quality=le_target.inverse_transform(y_test)
    ).to_csv(os.path.join(PROCESSED_DIR, "test_data.csv"), index=False)

    # Save label encoder
    joblib.dump(le_target, os.path.join(MODELS_DIR, "label_encoder.pkl"))

    # Train all models
    models  = get_models()
    results = train_and_evaluate(models, X_train, X_test, y_train, y_test, le_target, feature_names)

    # Leaderboard
    best_name = print_leaderboard(results)

    # Save charts
    print(f"\n🎨 Generating charts...", flush=True)
    save_charts(results, X_test, y_test, le_target, feature_names)

    print(f"\n{'='*55}", flush=True)
    print(f"✅ Training complete!", flush=True)
    print(f"   Best model : {best_name}", flush=True)
    print(f"   Models saved → {MODELS_DIR}", flush=True)
    print(f"   Charts saved → {OUTPUTS_DIR}", flush=True)
    print(f"\n✅ Run Step 5 next:", flush=True)
    print(f"   python scripts/05_evaluate_model.py", flush=True)


if __name__ == "__main__":
    main()
