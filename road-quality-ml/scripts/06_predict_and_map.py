"""
Script 06: Predict & Generate Road Quality Map
===============================================
Loads trained LightGBM model, runs predictions on a city's roads,
and generates an interactive color-coded Folium map:
  🟢 Green  → Good  quality roads
  🟡 Yellow → Fair  quality roads
  🔴 Red    → Poor  quality roads

Usage:
  python scripts/06_predict_and_map.py --city Berlin
  python scripts/06_predict_and_map.py --city Amsterdam
  python scripts/06_predict_and_map.py --all   (maps for all 3 cities)
"""

import os
import sys
import json
import argparse
import warnings
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from tqdm import tqdm

warnings.filterwarnings("ignore")

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR       = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR    = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR   = os.path.join(BASE_DIR, "outputs", "maps")

# Must match 04_train_model.py FEATURE_COLS exactly
FEATURE_COLS = [
    "highway_rank", "lanes_filled", "width_estimated",
    "road_length_m", "maxspeed_kmh",
    "smoothness_score", "has_smoothness_tag",
    "is_oneway", "has_streetlight", "is_bridge", "is_tunnel",
    "highway_type", "city",
]
CATEGORICAL_COLS = ["highway_type", "city"]

QUALITY_COLORS = {
    "Good": "#27ae60",
    "Fair": "#f39c12",
    "Poor": "#e74c3c",
}
QUALITY_WEIGHT = {"Good": 2, "Fair": 3, "Poor": 4}


def load_model():
    """Load the best trained model (LightGBM preferred)."""
    for name in ["lightgbm", "xgboost", "logisticregression"]:
        path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
        if os.path.exists(path):
            model = joblib.load(path)
            le_path = os.path.join(MODELS_DIR, "label_encoder.pkl")
            le = joblib.load(le_path) if os.path.exists(le_path) else None
            print(f"  ✅ Loaded model: {name}_model.pkl", flush=True)
            return model, le, name
    print("❌ No trained model found in models/")
    print("   Run 04_train_model.py first!")
    return None, None, None


def load_city_data(city_short: str):
    """Load feature rows + geometry for one city."""
    # Load features from labeled dataset
    labeled_path = os.path.join(PROCESSED_DIR, "labeled_dataset.csv")
    if not os.path.exists(labeled_path):
        print(f"  ❌ labeled_dataset.csv not found. Run scripts 02 and 03 first.")
        return None, None

    df = pd.read_csv(labeled_path)
    city_df = df[df["city"].str.lower() == city_short.lower()].reset_index(drop=True)

    if len(city_df) == 0:
        # Try case-insensitive match on first part of city name
        short_lower = city_short.split(",")[0].strip().lower()
        city_df = df[df["city"].str.lower().str.contains(short_lower)].reset_index(drop=True)

    if len(city_df) == 0:
        print(f"  ❌ City '{city_short}' not found in labeled dataset.")
        print(f"     Available cities: {df['city'].unique()}")
        return None, None

    # Load geometry from raw GeoJSON
    geojson_path = os.path.join(RAW_DIR, f"{city_short.lower()}_roads.geojson")
    if not os.path.exists(geojson_path):
        print(f"  ❌ GeoJSON not found: {geojson_path}")
        return None, None

    gdf = gpd.read_file(geojson_path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    # Align lengths
    min_len = min(len(city_df), len(gdf))
    city_df = city_df.iloc[:min_len].reset_index(drop=True)
    gdf     = gdf.iloc[:min_len].reset_index(drop=True)

    print(f"  Loaded {len(city_df):,} road segments for {city_short}", flush=True)
    return city_df, gdf


def predict_quality(model, le, city_df):
    """Run model prediction on city features."""
    from sklearn.preprocessing import LabelEncoder

    df = city_df.copy()
    available = [c for c in FEATURE_COLS if c in df.columns]

    # Encode categoricals the same way as training
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le_col = LabelEncoder()
            df[col] = le_col.fit_transform(df[col].astype(str))

    X = df[available].fillna(0).values

    y_pred_enc  = model.predict(X)
    y_pred_labels = le.inverse_transform(y_pred_enc) if le is not None else y_pred_enc
    return y_pred_labels


def create_map(gdf, predictions, city_name):
    """Create interactive Folium road quality map."""
    bounds = gdf.total_bounds
    center = [(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2]

    m = folium.Map(
        location=center,
        zoom_start=13,
        tiles="CartoDB positron",
        prefer_canvas=True
    )

    gdf = gdf.copy()
    gdf["predicted_quality"] = list(predictions)

    good_count = fair_count = poor_count = 0

    for _, row in tqdm(gdf.iterrows(), total=len(gdf), desc=f"  Drawing {city_name}", leave=False):
        quality = str(row.get("predicted_quality", "Fair"))
        color   = QUALITY_COLORS.get(quality, "#95a5a6")
        weight  = QUALITY_WEIGHT.get(quality, 2)

        if quality == "Good":  good_count += 1
        elif quality == "Fair": fair_count += 1
        elif quality == "Poor": poor_count += 1

        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        if geom.geom_type == "LineString":
            coords = [(lat, lon) for lon, lat in geom.coords]
        elif geom.geom_type == "MultiLineString":
            coords = [(lat, lon) for line in geom.geoms for lon, lat in line.coords]
        else:
            continue

        if len(coords) < 2:
            continue

        road_name = row.get("name", "Unnamed Road") or "Unnamed Road"
        hw_type   = row.get("highway", "road") or "road"
        tooltip   = f"<b>{road_name}</b><br>Type: {hw_type}<br>Quality: <b>{quality}</b>"

        folium.PolyLine(
            locations=coords,
            color=color,
            weight=weight,
            opacity=0.8,
            tooltip=tooltip,
        ).add_to(m)

    total = good_count + fair_count + poor_count

    # Legend
    legend_html = f"""
    <div style="
        position: fixed; bottom: 30px; left: 30px; z-index: 1000;
        background-color: white; padding: 15px 20px;
        border-radius: 10px; border: 2px solid #ccc;
        box-shadow: 2px 2px 6px rgba(0,0,0,0.3);
        font-family: Arial, sans-serif; font-size: 13px;
    ">
        <h4 style="margin: 0 0 10px 0; color: #2c3e50;">
            🌍 {city_name} Road Quality
        </h4>
        <div style="margin: 5px 0;">
            <span style="color: #27ae60; font-size: 18px;">━</span>
            <b>Good</b>: {good_count:,} roads ({good_count/max(total,1)*100:.1f}%)
        </div>
        <div style="margin: 5px 0;">
            <span style="color: #f39c12; font-size: 18px;">━</span>
            <b>Fair</b>: {fair_count:,} roads ({fair_count/max(total,1)*100:.1f}%)
        </div>
        <div style="margin: 5px 0;">
            <span style="color: #e74c3c; font-size: 18px;">━</span>
            <b>Poor</b>: {poor_count:,} roads ({poor_count/max(total,1)*100:.1f}%)
        </div>
        <hr style="margin: 8px 0; border-color: #eee;">
        <div style="font-size: 11px; color: #666;">
            Total: {total:,} road segments<br>
            Model: LightGBM Classifier<br>
            Data: OpenStreetMap © contributors
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    # Title bar
    title_html = f"""
    <div style="
        position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
        z-index: 1000; background: rgba(44, 62, 80, 0.9);
        color: white; padding: 10px 25px; border-radius: 8px;
        font-family: Arial; font-size: 15px; font-weight: bold;
        box-shadow: 2px 2px 6px rgba(0,0,0,0.4);
    ">
        🚦 Road Quality Map — {city_name}
    </div>
    """
    m.get_root().html.add_child(folium.Element(title_html))

    print(f"\n  📊 {city_name}: 🟢 Good {good_count:,}  🟡 Fair {fair_count:,}  🔴 Poor {poor_count:,}")
    return m


def generate_city_map(model, le, city_short):
    print(f"\n🗺️  Generating map for: {city_short}")

    city_df, gdf = load_city_data(city_short)
    if city_df is None:
        return

    print(f"  Running predictions...", flush=True)
    predictions = predict_quality(model, le, city_df)

    road_map = create_map(gdf, predictions, city_short)

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUTS_DIR, f"{city_short.lower()}_quality_map.html")
    road_map.save(out_path)
    print(f"  💾 Map saved → {out_path}")
    print(f"  🌐 Open in your browser to view the interactive map!")


def main():
    parser = argparse.ArgumentParser(description="Generate European Road Quality Maps")
    parser.add_argument("--city", type=str, help="City name (e.g., Berlin, Amsterdam, Vienna)")
    parser.add_argument("--all",  action="store_true", help="Generate maps for all 3 cities")
    args = parser.parse_args()

    print("\n🌍 European Road Quality — Interactive Map Generator")
    print("="*55)

    model, le, model_name = load_model()
    if model is None:
        return

    if args.all:
        cities_file = os.path.join(BASE_DIR, "data", "cities_list.json")
        with open(cities_file) as f:
            cities = json.load(f)["cities"]
        for city in cities:
            generate_city_map(model, le, city["short"])
    elif args.city:
        generate_city_map(model, le, args.city)
    else:
        print("\nUsage examples:")
        print("  python scripts/06_predict_and_map.py --city Berlin")
        print("  python scripts/06_predict_and_map.py --city Amsterdam")
        print("  python scripts/06_predict_and_map.py --all")


if __name__ == "__main__":
    main()
