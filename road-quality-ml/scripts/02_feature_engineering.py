"""
Script 02: Feature Engineering for European Roads
===================================================
Reads raw GeoJSON files, extracts and encodes ML features
from OSM tags, and saves a combined processed CSV.

IMPORTANT: OSMnx saves multi-value columns (highway, surface, smoothness, lanes)
as JSON arrays (OGR type 5) — geopandas skips these entirely.
We read the GeoJSON with Python's json module to get ALL fields.

Run: python scripts/02_feature_engineering.py
"""

import os
import json
import glob
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import shape
from tqdm import tqdm

warnings.filterwarnings("ignore")

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR       = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

# ── Highway Ranking (European road hierarchy) ───────────────────────────────
HIGHWAY_ORDER = {
    "motorway": 9, "motorway_link": 8, "trunk": 8, "trunk_link": 7,
    "primary": 7, "primary_link": 6, "secondary": 6, "secondary_link": 5,
    "tertiary": 5, "tertiary_link": 4, "unclassified": 3, "residential": 3,
    "living_street": 2, "pedestrian": 2, "service": 2, "track": 1,
    "footway": 1, "path": 1, "cycleway": 1, "steps": 0,
}

EU_WIDTH_DEFAULTS = {
    "motorway": 24.0, "motorway_link": 8.0, "trunk": 14.0, "trunk_link": 8.0,
    "primary": 12.0, "primary_link": 8.0, "secondary": 9.0, "secondary_link": 7.0,
    "tertiary": 7.0, "tertiary_link": 5.5, "unclassified": 5.5,
    "residential": 5.5, "living_street": 4.5, "service": 4.0,
    "track": 3.5, "footway": 2.0, "path": 1.5, "cycleway": 2.5,
}

SURFACE_QUALITY = {
    "asphalt": 5, "concrete": 5, "paved": 4, "chipseal": 4,
    "cobblestone": 3, "sett": 3, "compacted": 3, "fine_gravel": 2,
    "gravel": 2, "unpaved": 1, "dirt": 1, "sand": 1, "ground": 1, "grass": 0,
}

SMOOTHNESS_SCORE = {
    "excellent": 5, "good": 4, "intermediate": 3,
    "bad": 2, "very_bad": 1, "horrible": 0, "very_horrible": 0, "impassable": 0,
}


def extract_scalar(val):
    """Get scalar from any OSM value: could be str, list, None, int, float."""
    if val is None:
        return None
    if isinstance(val, list):
        return val[0] if len(val) > 0 else None
    return val


def load_geojson_fast(fpath: str) -> tuple[pd.DataFrame, list]:
    """
    Read GeoJSON with Python json module — preserves list-type OSM fields
    that geopandas silently drops (OGR type 5).
    Returns (props_df, geometries_list).
    """
    print(f"  📖 Reading GeoJSON with json module...", flush=True)
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)

    features  = data.get("features", [])
    props_list = []
    geoms      = []

    for feat in features:
        props = feat.get("properties") or {}
        props_list.append(props)
        try:
            geom = shape(feat["geometry"]) if feat.get("geometry") else None
        except Exception:
            geom = None
        geoms.append(geom)

    props_df = pd.DataFrame(props_list)
    return props_df, geoms


def extract_features(props_df: pd.DataFrame, geoms: list, city_name: str) -> pd.DataFrame:
    n  = len(props_df)
    df = pd.DataFrame(index=range(n))

    def get_col(col_name):
        """Return column or array of None — very fast."""
        if col_name in props_df.columns:
            return props_df[col_name].tolist()
        return [None] * n

    def get_scalar_series(col_name):
        return [extract_scalar(v) for v in get_col(col_name)]

    # ── 1. Highway type ──────────────────────────────────────────────────
    hw_raw = get_scalar_series("highway")
    df["highway_type"] = [
        str(v).strip().lower() if v is not None else "unclassified"
        for v in hw_raw
    ]
    df["highway_rank"] = df["highway_type"].map(HIGHWAY_ORDER).fillna(3).astype(float)

    # ── 2. Lanes (real OSM data in Europe ~6-19%) ────────────────────────
    def parse_lanes(v):
        v = extract_scalar(v)
        if v is None: return np.nan
        try: return float(str(v).strip().split(";")[0])
        except: return np.nan

    df["lanes"] = [parse_lanes(v) for v in get_col("lanes")]

    # ── 3. Width ────────────────────────────────────────────────────────
    def parse_width(v):
        v = extract_scalar(v)
        if v is None: return np.nan
        s = str(v).replace("m","").replace(" ","").strip()
        if "-" in s:
            try:
                a, b = s.split("-"); return (float(a) + float(b)) / 2
            except: return np.nan
        try: return float(s)
        except: return np.nan

    df["width_actual"] = [parse_width(v) for v in get_col("width")]
    df["width_estimated"] = [
        row["width_actual"] if not pd.isna(row["width_actual"])
        else (
            row["lanes"] * 3.5 if not pd.isna(row["lanes"])
            else EU_WIDTH_DEFAULTS.get(row["highway_type"], 6.0)
        )
        for _, row in df[["width_actual","lanes","highway_type"]].iterrows()
    ]

    # ── 4. Road length ───────────────────────────────────────────────────
    lengths = get_scalar_series("length")
    df["road_length_m"] = [
        float(v) if v is not None else 50.0 for v in lengths
    ]

    # ── 5. Surface (real in Europe ~57-73%) ─────────────────────────────
    surf_raw = get_scalar_series("surface")
    df["surface_type"] = [
        str(v).strip().lower() if v is not None else "unknown"
        for v in surf_raw
    ]
    df["surface_quality"] = df["surface_type"].map(SURFACE_QUALITY)
    df["has_surface_tag"] = (df["surface_type"] != "unknown").astype(int)

    # ── 6. Smoothness (real in Europe ~15-35%) ─── KEY FEATURE ──────────
    smooth_raw = get_scalar_series("smoothness")
    df["smoothness_score"] = [
        SMOOTHNESS_SCORE.get(str(v).strip().lower(), np.nan) if v is not None else np.nan
        for v in smooth_raw
    ]
    df["has_smoothness_tag"] = df["smoothness_score"].notna().astype(int)

    # ── 7. Maxspeed (real in Europe ~70-85%) ────────────────────────────
    eu_speed_defaults = {
        "motorway": 130, "trunk": 100, "primary": 70, "secondary": 60,
        "tertiary": 50, "residential": 30, "living_street": 10, "service": 20
    }
    def parse_speed(v):
        v = extract_scalar(v)
        if v is None: return None
        s = str(v).strip().lower()
        if s in ["walk","foot"]: return 10.0
        if "mph" in s:
            try: return float(s.replace("mph","").strip()) * 1.60934
            except: return None
        try: return float(s)
        except: return None

    speeds  = [parse_speed(v) for v in get_col("maxspeed")]
    df["maxspeed_kmh"] = [
        sp if sp is not None
        else eu_speed_defaults.get(ht, 50.0)
        for sp, ht in zip(speeds, df["highway_type"])
    ]

    # ── 8. Oneway ────────────────────────────────────────────────────────
    def parse_bool(v):
        v = extract_scalar(v)
        return 1 if str(v).strip().lower() in ("yes","true","1") else 0

    df["is_oneway"] = [parse_bool(v) for v in get_col("oneway")]

    # ── 9. Lit (real in Europe ~20-40%) ─────────────────────────────────
    df["has_streetlight"] = [
        1 if str(extract_scalar(v)).strip().lower() in ("yes","24/7","automatic","dusk-dawn")
        else 0
        for v in get_col("lit")
    ]

    # ── 10. Lanes filled ────────────────────────────────────────────────
    df["lanes_filled"] = [
        row["lanes"] if not pd.isna(row["lanes"])
        else max(1.0, row["width_estimated"] / 3.5)
        for _, row in df[["lanes","width_estimated"]].iterrows()
    ]
    df["lanes_filled"] = df["lanes_filled"].clip(lower=1, upper=8)

    # ── 11. Bridge / Tunnel ─────────────────────────────────────────────
    df["is_bridge"] = [parse_bool(v) for v in get_col("bridge")]
    df["is_tunnel"] = [parse_bool(v) for v in get_col("tunnel")]

    # ── 12. City ────────────────────────────────────────────────────────
    df["city"] = city_name

    return df


def process_all_cities():
    geojson_files = sorted(glob.glob(os.path.join(RAW_DIR, "*_roads.geojson")))

    if not geojson_files:
        print("❌ No GeoJSON files found in data/raw/")
        print("   Run 01_collect_osm_data.py first!")
        return

    print(f"\n🔧 Feature Engineering — European Roads")
    print(f"{'='*60}")
    print(f"Found {len(geojson_files)} city files to process")
    print(f"Reading GeoJSON with json module (handles OSMnx list-type fields)\n")

    all_dfs = []

    for fpath in geojson_files:
        city_name = os.path.basename(fpath).replace("_roads.geojson", "").capitalize()
        print(f"\n{'─'*60}", flush=True)
        print(f"📍 {city_name}", flush=True)

        try:
            props_df, geoms = load_geojson_fast(fpath)
            print(f"  Rows: {len(props_df):,}  |  Columns: {props_df.shape[1]}", flush=True)

            # Show what tag columns are available
            key_tags = ["highway", "surface", "smoothness", "lanes", "maxspeed", "lit"]
            coverage = {
                tag: f"{props_df[tag].notna().sum():,} ({props_df[tag].notna().mean()*100:.1f}%)"
                for tag in key_tags if tag in props_df.columns
            }
            print(f"  Tag coverage:", flush=True)
            for tag, cov in coverage.items():
                print(f"    {tag:<12}: {cov}", flush=True)

            features_df = extract_features(props_df, geoms, city_name)

            sm_pct = features_df["has_smoothness_tag"].mean() * 100
            su_pct = features_df["has_surface_tag"].mean() * 100
            print(f"\n  ✅ Features extracted:", flush=True)
            print(f"     smoothness_score tagged : {sm_pct:.1f}%  ← real ground truth", flush=True)
            print(f"     surface quality tagged  : {su_pct:.1f}%  ← real surface data", flush=True)

            all_dfs.append(features_df)

        except Exception as e:
            import traceback
            print(f"  ❌ Error: {e}")
            traceback.print_exc()
            continue

    if not all_dfs:
        print("\n❌ No data processed.")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"\n{'='*60}")
    print(f"✅ Combined: {len(combined):,} rows × {combined.shape[1]} columns")

    # Overall stats
    print(f"\n📊 Feature Quality Summary:")
    print(f"  smoothness tags : {combined['has_smoothness_tag'].sum():>8,} ({combined['has_smoothness_tag'].mean()*100:.1f}%)")
    print(f"  surface tags    : {combined['has_surface_tag'].sum():>8,} ({combined['has_surface_tag'].mean()*100:.1f}%)")
    print(f"  highway types   : {combined['highway_type'].nunique()} unique values")
    print(f"  avg lanes       : {combined['lanes_filled'].mean():.2f}")

    out_path = os.path.join(PROCESSED_DIR, "features_all_cities.csv")
    combined.to_csv(out_path, index=False)
    print(f"\n💾 Saved → {out_path}")
    print(f"\n✅ Step 2 complete! Run Step 3 next:")
    print(f"   python scripts/03_label_generation.py")


if __name__ == "__main__":
    process_all_cities()
