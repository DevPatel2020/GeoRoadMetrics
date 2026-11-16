"""
Script 03: Label Generation — Road Quality for European Roads
=============================================================
Generates road quality labels (Good / Fair / Poor) using:

PRIORITY 1: OSM 'smoothness' tag — REAL ground truth (15-35% in Europe!)
PRIORITY 2: OSM 'surface' tag quality score (57-73% in Europe)
PRIORITY 3: Infrastructure rules (highway type, lanes, speed, lighting)

Reads GeoJSON with Python's json module — geopandas silently drops
list-type fields like smoothness/surface (OGR type 5 error).

Run: python scripts/03_label_generation.py
"""

import os
import glob
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR       = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
INPUT_FILE    = os.path.join(PROCESSED_DIR, "features_all_cities.csv")
OUTPUT_FILE   = os.path.join(PROCESSED_DIR, "labeled_dataset.csv")

# ── OSM Smoothness → Quality ────────────────────────────────────────────────
SMOOTHNESS_MAP = {
    "excellent":    "Good",
    "good":         "Good",
    "intermediate": "Fair",
    "bad":          "Poor",
    "very_bad":     "Poor",
    "horrible":     "Poor",
    "very_horrible":"Poor",
    "impassable":   "Poor",
}

# ── Surface → Quality ───────────────────────────────────────────────────────
SURFACE_MAP = {
    "asphalt":      "Good",
    "concrete":     "Good",
    "paved":        "Good",
    "chipseal":     "Fair",
    "cobblestone":  "Fair",
    "sett":         "Fair",
    "compacted":    "Fair",
    "fine_gravel":  "Fair",
    "gravel":       "Fair",
    "unpaved":      "Poor",
    "dirt":         "Poor",
    "sand":         "Poor",
    "ground":       "Poor",
    "grass":        "Poor",
}


def load_osm_tags_from_raw() -> tuple:
    """
    Read smoothness + surface directly from GeoJSON using json module.
    geopandas skips list-type OSMnx fields (OGR type 5 error).
    """
    print("  📖 Reading smoothness & surface from raw GeoJSON files...", flush=True)
    smoothness_all, surface_all = [], []

    for fpath in sorted(glob.glob(os.path.join(RAW_DIR, "*_roads.geojson"))):
        city_name = os.path.basename(fpath).replace("_roads.geojson", "").capitalize()

        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)

        features = data.get("features", [])
        n = len(features)

        smoothness_vals, surface_vals = [], []

        for feat in features:
            props = feat.get("properties") or {}

            sm = props.get("smoothness")
            if isinstance(sm, list): sm = sm[0] if sm else None
            smoothness_vals.append(sm)

            su = props.get("surface")
            if isinstance(su, list): su = su[0] if su else None
            surface_vals.append(su)

        sm_n = sum(1 for v in smoothness_vals if v is not None)
        su_n = sum(1 for v in surface_vals   if v is not None)
        print(f"    {city_name:<12}: smoothness {sm_n:>7,}/{n:>8,} ({sm_n/n*100:.1f}%)  "
              f"surface {su_n:>7,}/{n:>8,} ({su_n/n*100:.1f}%)", flush=True)

        smoothness_all.append(pd.Series(smoothness_vals))
        surface_all.append(pd.Series(surface_vals))

    return (
        pd.concat(smoothness_all, ignore_index=True),
        pd.concat(surface_all,    ignore_index=True),
    )


def rule_based_label(row: pd.Series) -> str:
    """
    Infrastructure-only fallback — no surface_quality to avoid leakage.
    """
    hw    = str(row.get("highway_type", "")).lower()
    lanes = float(row.get("lanes_filled", 2.0))
    speed = float(row.get("maxspeed_kmh", 50.0))
    lit   = int(row.get("has_streetlight", 0))
    rank  = float(row.get("highway_rank",  3.0))

    if hw in ["motorway", "trunk"]:              return "Good"
    if hw == "primary":
        return "Good" if lanes >= 2 and speed >= 60 else "Fair"
    if hw in ["secondary", "secondary_link"]:    return "Fair"
    if hw == "tertiary":
        return "Fair" if lit == 1 else "Poor"
    if hw in ["residential", "living_street", "pedestrian"]:
        return "Fair" if lit == 1 else "Poor"
    if hw in ["service", "track", "path", "footway", "cycleway", "steps"]:
        return "Poor"
    if rank >= 7: return "Good"
    if rank >= 5: return "Fair"
    return "Poor"


def generate_labels(df: pd.DataFrame,
                    smoothness_series: pd.Series,
                    surface_series: pd.Series) -> pd.DataFrame:
    labels, sources = [], []

    for i, row in df.iterrows():
        label, source = None, None

        # Priority 1: smoothness tag
        if i < len(smoothness_series):
            sm = smoothness_series.iloc[i]
            if sm is not None and sm is not np.nan and str(sm).strip() != "":
                mapped = SMOOTHNESS_MAP.get(str(sm).strip().lower())
                if mapped:
                    label, source = mapped, "smoothness_tag"

        # Priority 2: surface tag
        if label is None and i < len(surface_series):
            su = surface_series.iloc[i]
            if su is not None and su is not np.nan and str(su).strip() != "":
                mapped = SURFACE_MAP.get(str(su).strip().lower())
                if mapped:
                    label, source = mapped, "surface_tag"

        # Priority 3: infrastructure rules
        if label is None:
            label, source = rule_based_label(row), "infrastructure_rules"

        labels.append(label)
        sources.append(source)

    df = df.copy()
    df["road_quality"] = labels
    df["label_source"] = sources
    return df


def main():
    print("\n🏷️  Label Generation — European Road Quality", flush=True)
    print("=" * 60, flush=True)
    print("Priority 1: smoothness tag (real OSM ground truth)", flush=True)
    print("Priority 2: surface tag (57-73% in Europe)", flush=True)
    print("Priority 3: infrastructure rules (no leakage)", flush=True)

    if not os.path.exists(INPUT_FILE):
        print(f"❌ Features CSV not found: {INPUT_FILE}")
        print("   Run 02_feature_engineering.py first!")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"\nLoaded: {len(df):,} road segments\n", flush=True)

    smoothness_series, surface_series = load_osm_tags_from_raw()
    df = generate_labels(df, smoothness_series, surface_series)

    # Stats
    print(f"\n📊 Label Distribution:", flush=True)
    counts = df["road_quality"].value_counts()
    total  = len(df)
    for label in ["Good", "Fair", "Poor"]:
        cnt = counts.get(label, 0)
        print(f"  {label:5s}: {cnt:>8,} ({cnt/total*100:.1f}%)", flush=True)

    print(f"\n📊 Label Sources:", flush=True)
    for src, cnt in df["label_source"].value_counts().items():
        real = "← REAL OSM data" if "tag" in src else "← rule-based"
        print(f"  {src:<25}: {cnt:,} ({cnt/total*100:.1f}%) {real}", flush=True)

    print(f"\n📊 Label by City:", flush=True)
    city_q = df.groupby("city")["road_quality"].value_counts(normalize=True).unstack(fill_value=0) * 100
    for col in ["Good", "Fair", "Poor"]:
        if col not in city_q.columns: city_q[col] = 0.0
    print(city_q[["Good", "Fair", "Poor"]].round(1).to_string(), flush=True)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n💾 Saved → {OUTPUT_FILE}", flush=True)
    print(f"   Rows: {len(df):,} | Columns: {df.shape[1]}", flush=True)
    print(f"\n✅ Step 3 complete! Run Step 4 next:", flush=True)
    print(f"   python scripts/04_train_model.py", flush=True)


if __name__ == "__main__":
    main()
