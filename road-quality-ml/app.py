"""
GeoRoadMetrics — Road Quality Prediction Web App
=================================================
Streamlit app that showcases the trained ML models.

Run: streamlit run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GeoRoadMetrics — Road Quality Prediction",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 700; color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem; color: #555; margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem; border-radius: 12px; color: white; text-align: center;
    }
    .metric-card h2 { margin: 0; font-size: 2rem; }
    .metric-card p { margin: 0; font-size: 0.9rem; opacity: 0.85; }
    .pred-good {
        background: linear-gradient(135deg, #27ae60, #2ecc71);
        padding: 1.5rem; border-radius: 12px; text-align: center;
        color: white; font-size: 1.8rem; font-weight: 700;
    }
    .pred-fair {
        background: linear-gradient(135deg, #f39c12, #e67e22);
        padding: 1.5rem; border-radius: 12px; text-align: center;
        color: white; font-size: 1.8rem; font-weight: 700;
    }
    .pred-poor {
        background: linear-gradient(135deg, #e74c3c, #c0392b);
        padding: 1.5rem; border-radius: 12px; text-align: center;
        color: white; font-size: 1.8rem; font-weight: 700;
    }
    .prob-bar { border-radius: 8px; padding: 0.8rem; margin-bottom: 0.5rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px; font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ── Model Loading (cached) ──────────────────────────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    for name in ["xgboost", "lightgbm", "logisticregression"]:
        path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    return models, le, scaler


HIGHWAY_ORDER = {
    "motorway": 9, "motorway_link": 8, "trunk": 8, "trunk_link": 7,
    "primary": 7, "primary_link": 6, "secondary": 6, "secondary_link": 5,
    "tertiary": 5, "tertiary_link": 4, "unclassified": 3, "residential": 3,
    "living_street": 2, "pedestrian": 2, "service": 2, "track": 1,
    "footway": 1, "path": 1, "cycleway": 1, "steps": 0,
}

SMOOTHNESS_SCORE = {
    "unknown": 0, "excellent": 5, "good": 4, "intermediate": 3,
    "bad": 2, "very_bad": 1, "horrible": 0,
}

HIGHWAY_TYPES = list(HIGHWAY_ORDER.keys())
CITIES = ["Berlin", "Amsterdam", "Vienna"]
MODEL_DISPLAY = {
    "xgboost": "🥇 XGBoost (85.88%)",
    "lightgbm": "🥈 LightGBM (84.31%)",
    "logisticregression": "🥉 Logistic Regression (83.65%)",
}


# ══════════════════════════════════════════════════════════════════════════════
#                            SIDEBAR NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.image("https://img.icons8.com/color/96/road.png", width=60)
st.sidebar.markdown("## 🚦 GeoRoadMetrics")
st.sidebar.markdown("Road Quality Prediction")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Dashboard", "🔮 Live Prediction", "📊 Model Performance", "ℹ️ About"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<small>Built with Streamlit · Models trained on 2.1M European road segments</small>",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
#                            PAGE 1: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.markdown('<p class="main-header">🚦 GeoRoadMetrics — Road Quality Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Predicting road quality (Good · Fair · Poor) using Machine Learning on OpenStreetMap data</p>', unsafe_allow_html=True)

    # ── Key Metrics Row ──────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><h2>2.1M</h2><p>Road Segments</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><h2>3</h2><p>European Cities</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><h2>85.88%</h2><p>Best Accuracy</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><h2>0.831</h2><p>F1 Macro Score</p></div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Leaderboard ──────────────────────────────────────────────────────
    st.subheader("🏆 Model Leaderboard")
    lb_path = os.path.join(OUTPUTS_DIR, "leaderboard.csv")
    if os.path.exists(lb_path):
        lb = pd.read_csv(lb_path)
        lb.columns = ["Model", "Accuracy", "F1 Macro"]
        lb["Accuracy"] = lb["Accuracy"].apply(lambda x: f"{x*100:.2f}%")
        lb["F1 Macro"] = lb["F1 Macro"].apply(lambda x: f"{x:.4f}")
        lb.insert(0, "Rank", ["🥇", "🥈", "🥉"])
        st.dataframe(lb, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Charts ───────────────────────────────────────────────────────────
    st.subheader("📈 Training Results")
    col1, col2 = st.columns(2)

    mc_path = os.path.join(OUTPUTS_DIR, "model_comparison.png")
    cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")

    with col1:
        if os.path.exists(mc_path):
            st.image(mc_path, caption="Model Accuracy & F1 Comparison", use_container_width=True)
    with col2:
        if os.path.exists(cm_path):
            st.image(cm_path, caption="XGBoost Confusion Matrix", use_container_width=True)

    # ── Quality by City ──────────────────────────────────────────────────
    qc_path = os.path.join(OUTPUTS_DIR, "quality_by_city.png")
    if os.path.exists(qc_path):
        st.subheader("🌍 Road Quality by City")
        st.image(qc_path, caption="Predicted quality distribution across Berlin, Amsterdam, Vienna", use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#                          PAGE 2: LIVE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Live Prediction":
    st.markdown('<p class="main-header">🔮 Predict Road Quality</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Enter road features below and get an instant Good / Fair / Poor prediction</p>', unsafe_allow_html=True)

    models, le, scaler = load_models()

    if not models:
        st.error("❌ No trained models found in models/ folder. Run the training pipeline first.")
        st.stop()

    # ── Model Selector ───────────────────────────────────────────────────
    model_key = st.selectbox(
        "Select Model",
        list(models.keys()),
        format_func=lambda x: MODEL_DISPLAY.get(x, x),
    )

    st.markdown("---")
    st.subheader("🛣️ Road Features")

    # ── Input Form ───────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        highway_type = st.selectbox("Highway Type", HIGHWAY_TYPES, index=HIGHWAY_TYPES.index("residential"))
        lanes = st.slider("Number of Lanes", 1, 8, 2)
        width = st.slider("Road Width (meters)", 2.0, 25.0, 5.5, 0.5)
        road_length = st.slider("Road Length (meters)", 10.0, 5000.0, 200.0, 10.0)

    with col2:
        maxspeed = st.slider("Speed Limit (km/h)", 10, 130, 50, 5)
        smoothness = st.selectbox("Smoothness", list(SMOOTHNESS_SCORE.keys()), index=0)
        city = st.selectbox("City", CITIES, index=0)

    with col3:
        has_streetlight = st.checkbox("Has Streetlight", value=False)
        is_oneway = st.checkbox("Is One-way", value=False)
        is_bridge = st.checkbox("Is Bridge", value=False)
        is_tunnel = st.checkbox("Is Tunnel", value=False)

    st.markdown("---")

    # ── Predict Button ───────────────────────────────────────────────────
    if st.button("🚀  Predict Road Quality", use_container_width=True, type="primary"):
        # Build feature vector (must match FEATURE_COLS order from training)
        highway_rank = HIGHWAY_ORDER.get(highway_type, 3)
        sm_score = SMOOTHNESS_SCORE.get(smoothness, 0)
        has_sm_tag = 0 if smoothness == "unknown" else 1

        # Label-encode categoricals (same as training)
        # During training, LabelEncoder was fit on training data
        # We'll use simple ordinal encoding matching the training order
        hw_types_sorted = sorted(set(HIGHWAY_TYPES))
        hw_encoded = hw_types_sorted.index(highway_type) if highway_type in hw_types_sorted else 0

        cities_sorted = sorted(CITIES)
        city_encoded = cities_sorted.index(city) if city in cities_sorted else 0

        features = np.array([[
            highway_rank,       # highway_rank
            float(lanes),       # lanes_filled
            width,              # width_estimated
            road_length,        # road_length_m
            float(maxspeed),    # maxspeed_kmh
            float(sm_score),    # smoothness_score
            float(has_sm_tag),  # has_smoothness_tag
            float(is_oneway),   # is_oneway
            float(has_streetlight),  # has_streetlight
            float(is_bridge),   # is_bridge
            float(is_tunnel),   # is_tunnel
            float(hw_encoded),  # highway_type (encoded)
            float(city_encoded),# city (encoded)
        ]])

        # Scale for Logistic Regression
        model = models[model_key]
        if model_key == "logisticregression" and scaler:
            features_input = scaler.transform(features)
        else:
            features_input = features

        # Predict
        pred_encoded = model.predict(features_input)[0]
        pred_label = le.inverse_transform([pred_encoded])[0]

        # Probabilities
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features_input)[0]
            prob_dict = {le.inverse_transform([i])[0]: p for i, p in enumerate(probs)}
        else:
            prob_dict = {pred_label: 1.0}

        # ── Display Result ───────────────────────────────────────────────
        st.markdown("---")

        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            css_class = {"Good": "pred-good", "Fair": "pred-fair", "Poor": "pred-poor"}.get(pred_label, "pred-fair")
            emoji = {"Good": "🟢", "Fair": "🟡", "Poor": "🔴"}.get(pred_label, "⚪")
            st.markdown(f'<div class="{css_class}">{emoji} {pred_label}</div>', unsafe_allow_html=True)
            st.markdown(f"<center><small>Predicted by {MODEL_DISPLAY.get(model_key, model_key)}</small></center>", unsafe_allow_html=True)

        with res_col2:
            st.subheader("Prediction Probabilities")
            for label in ["Good", "Fair", "Poor"]:
                prob = prob_dict.get(label, 0)
                color = {"Good": "#27ae60", "Fair": "#f39c12", "Poor": "#e74c3c"}[label]
                bar_width = int(prob * 100)
                st.markdown(
                    f'<div class="prob-bar" style="background: linear-gradient(90deg, {color} {bar_width}%, #f0f0f0 {bar_width}%)">'
                    f'<strong>{label}</strong>: {prob*100:.1f}%</div>',
                    unsafe_allow_html=True,
                )

        # ── Feature Summary ──────────────────────────────────────────────
        with st.expander("📋 Feature Values Used"):
            feat_df = pd.DataFrame({
                "Feature": [
                    "Highway Type", "Highway Rank", "Lanes", "Width (m)",
                    "Length (m)", "Speed (km/h)", "Smoothness", "Smoothness Score",
                    "Streetlight", "One-way", "Bridge", "Tunnel", "City"
                ],
                "Value": [
                    highway_type, highway_rank, lanes, width,
                    road_length, maxspeed, smoothness, sm_score,
                    "Yes" if has_streetlight else "No",
                    "Yes" if is_oneway else "No",
                    "Yes" if is_bridge else "No",
                    "Yes" if is_tunnel else "No",
                    city,
                ]
            })
            st.dataframe(feat_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#                       PAGE 3: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Performance":
    st.markdown('<p class="main-header">📊 Model Performance & Analysis</p>', unsafe_allow_html=True)

    # ── Confusion Matrix ─────────────────────────────────────────────────
    st.subheader("🔢 Confusion Matrix (XGBoost)")
    cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    if os.path.exists(cm_path):
        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(cm_path, use_container_width=True)
        with col2:
            st.markdown("""
            **How to read this:**
            - **Rows** = Actual quality
            - **Columns** = Predicted quality
            - **Diagonal** = Correct predictions
            - **Off-diagonal** = Errors

            **Key insights:**
            - Poor roads: **97.4% recall** — catches almost all bad roads
            - Good roads: **98.5% precision** — very reliable when it says Good
            - Fair is hardest — smallest class (12.4%)
            """)

    st.markdown("---")

    # ── Classification Report ────────────────────────────────────────────
    st.subheader("📋 Classification Report")
    cr_path = os.path.join(OUTPUTS_DIR, "classification_report.csv")
    if os.path.exists(cr_path):
        cr = pd.read_csv(cr_path, index_col=0)
        cr = cr.round(4)
        st.dataframe(cr, use_container_width=True)

    st.markdown("---")

    # ── Feature Importance ───────────────────────────────────────────────
    st.subheader("🔑 Feature Importance (LightGBM)")
    fi_path = os.path.join(OUTPUTS_DIR, "feature_importance.png")
    fi_csv  = os.path.join(OUTPUTS_DIR, "feature_importance.csv")

    col1, col2 = st.columns([2, 1])
    with col1:
        if os.path.exists(fi_path):
            st.image(fi_path, use_container_width=True)
    with col2:
        if os.path.exists(fi_csv):
            fi = pd.read_csv(fi_csv).sort_values("importance", ascending=False)
            st.dataframe(fi, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Model Comparison ─────────────────────────────────────────────────
    st.subheader("📈 Model Comparison")
    mc_path = os.path.join(OUTPUTS_DIR, "model_comparison.png")
    if os.path.exists(mc_path):
        st.image(mc_path, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#                           PAGE 4: ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown('<p class="main-header">ℹ️ About This Project</p>', unsafe_allow_html=True)

    st.markdown("""
    ### 🎯 Objective
    Predict road quality (**Good / Fair / Poor**) using freely available OpenStreetMap data,
    eliminating the need for expensive manual road surveys.

    ---

    ### 🔧 Methodology

    **Step 1 — Data Collection**
    - Downloaded complete road networks for **Berlin, Amsterdam, Vienna** using OSMnx
    - Collected **2.1 million** road segments with attributes: surface, smoothness, lanes, speed, lighting

    **Step 2 — Feature Engineering**
    - Extracted **13 numerical features** from raw OSM tags
    - Handled missing values with European road defaults
    - Encoded categorical features (highway type, city) with LabelEncoder

    **Step 3 — Label Generation**
    - **Priority 1:** OSM `smoothness` tag → direct quality mapping (~28% of roads)
    - **Priority 2:** OSM `surface` tag → material-based quality (~44% of roads)
    - **Priority 3:** Infrastructure rules → lane count, speed, lighting (~28%)

    **Step 4 — Model Training**
    - Subsampled to **150,000 rows** (80/20 train-test split)
    - Trained **XGBoost, LightGBM, Logistic Regression**
    - Handled class imbalance with `class_weight="balanced"`

    ---

    ### ⚠️ Data Leakage Prevention
    > Surface type (`asphalt`, `cobblestone`, `dirt`) is used to **generate labels** but is
    > **excluded from training features**. Including it would let the model memorize the answer,
    > giving fake 100% accuracy. We caught this bug during initial testing and fixed it.

    ---

    ### 🛠️ Tech Stack
    """)

    tech_cols = st.columns(4)
    tech = [
        ("🐍 Python 3.12", "Core language"),
        ("📊 Scikit-learn", "ML framework"),
        ("🚀 XGBoost", "Best model (85.88%)"),
        ("🌿 LightGBM", "Fast gradient boosting"),
        ("🗺️ OSMnx", "OSM data collection"),
        ("📐 GeoPandas", "Geospatial processing"),
        ("🎨 Streamlit", "Web dashboard"),
        ("📈 Matplotlib", "Visualization"),
    ]
    for i, (name, desc) in enumerate(tech):
        with tech_cols[i % 4]:
            st.markdown(f"**{name}**<br><small>{desc}</small>", unsafe_allow_html=True)

    st.markdown("""
    ---

    ### 👤 Developer
    **Dev Patel** — GeoRoadMetrics Project

    ### 📚 References
    - [OpenStreetMap](https://www.openstreetmap.org) — Crowdsourced map data
    - [OSMnx](https://github.com/gboeing/osmnx) — Boeing, G. (2017)
    - [XGBoost](https://xgboost.readthedocs.io) — Chen & Guestrin (2016)
    - [LightGBM](https://lightgbm.readthedocs.io) — Ke et al. (2017)
    """)
