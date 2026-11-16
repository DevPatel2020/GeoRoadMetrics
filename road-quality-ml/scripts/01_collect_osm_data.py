"""
Script 01: Collect OSM Road Data for European Cities
====================================================
Downloads road network data for European cities listed in cities_list.json
using OSMnx and saves raw GeoDataFrames as GeoJSON files.

European OSM data has excellent attribute coverage:
  - smoothness: 10-30% tagged (vs <0.1% in India)
  - surface: 60-80% tagged (vs <5% in India)
  - lanes: 50-70% tagged (vs <10% in India)
  - maxspeed: 70-85% tagged (vs <5% in India)
  - lit: 20-40% tagged (vs <1% in India)

Run: python scripts/01_collect_osm_data.py
"""

import os
import sys
import json
import time
import warnings

warnings.filterwarnings("ignore")

def log(msg):
    print(msg, flush=True)

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
RAW_DIR     = os.path.join(DATA_DIR, "raw")
CACHE_DIR   = os.path.join(DATA_DIR, "osm_cache")
CITIES_FILE = os.path.join(DATA_DIR, "cities_list.json")

os.makedirs(RAW_DIR,   exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

log("📦 Loading libraries...")
import pandas as pd
import geopandas as gpd
log("  pandas & geopandas loaded ✅")
import osmnx as ox
log("  osmnx loaded ✅")

# ── OSMnx Configuration ─────────────────────────────────────────────────────
ox.settings.log_console     = False
ox.settings.use_cache       = True
ox.settings.cache_folder    = CACHE_DIR
ox.settings.timeout         = 300
# Request ALL quality-related tags
ox.settings.useful_tags_way = [
    "highway", "name", "lanes", "width", "surface",
    "smoothness", "maxspeed", "oneway", "lit", "ref",
    "surface:quality", "tracktype", "access", "bicycle",
    "foot", "tunnel", "bridge", "junction"
]


def download_city_roads(city_name: str, short_name: str) -> gpd.GeoDataFrame | None:
    try:
        log(f"  🌐 Querying OSM for: {city_name}")
        G = ox.graph_from_place(
            city_name,
            network_type="all",
            simplify=True,
            retain_all=False,
        )
        log(f"  ✅ Graph downloaded — converting to GeoDataFrame...")
        edges = ox.graph_to_gdfs(G, nodes=False, edges=True).reset_index()
        edges["city"]       = short_name
        edges["city_full"]  = city_name
        edges["query_time"] = pd.Timestamp.now().isoformat()
        log(f"  ✅ {short_name}: {len(edges):,} road segments")
        return edges
    except Exception as e:
        log(f"  ❌ Failed for {city_name}: {e}")
        return None


def save_city_data(gdf: gpd.GeoDataFrame, short_name: str):
    output_path = os.path.join(RAW_DIR, f"{short_name.lower()}_roads.geojson")
    keep_cols = [
        "geometry", "city", "highway", "name", "lanes", "width",
        "surface", "smoothness", "maxspeed", "oneway", "lit",
        "ref", "length", "bridge", "tunnel", "junction"
    ]
    available = [c for c in keep_cols if c in gdf.columns]
    gdf_save  = gdf[available].copy()
    if gdf_save.crs is None:
        gdf_save = gdf_save.set_crs("EPSG:4326")
    elif gdf_save.crs.to_epsg() != 4326:
        gdf_save = gdf_save.to_crs("EPSG:4326")
    gdf_save.to_file(output_path, driver="GeoJSON")
    log(f"  💾 Saved → {output_path}")


def collect_all_cities():
    with open(CITIES_FILE, "r") as f:
        cities_data = json.load(f)
    cities = cities_data["cities"]

    log(f"\n{'='*60}")
    log(f"🇪🇺 European Road Quality ML — Data Collection")
    log(f"{'='*60}")
    log(f"Cities  : {len(cities)} European cities")
    log(f"Region  : {cities_data['metadata']['region']}")
    log(f"Raw dir : {RAW_DIR}")
    log(f"Cache   : {CACHE_DIR}")
    log(f"\nKey advantage: European OSM has rich attribute data")
    log(f"  smoothness tagged: ~10-30% | surface tagged: ~60-80%")
    log(f"  lanes tagged: ~50-70% | maxspeed tagged: ~70-85%")
    log("")

    summary = []

    for i, city in enumerate(cities, 1):
        log(f"\n[{i}/{len(cities)}] ─── {city['short']} ({city['country']}, Tier {city['tier']}) ───")

        out_path = os.path.join(RAW_DIR, f"{city['short'].lower()}_roads.geojson")
        if os.path.exists(out_path):
            size_mb = os.path.getsize(out_path) / 1_000_000
            log(f"  ⏭️  Already downloaded ({size_mb:.1f} MB) — skipping")
            summary.append({"city": city["short"], "status": "skipped"})
            continue

        start = time.time()
        gdf   = download_city_roads(city["name"], city["short"])

        if gdf is not None:
            save_city_data(gdf, city["short"])
            elapsed = time.time() - start

            # Report tag coverage
            smoothness_pct = (gdf["smoothness"].notna().sum() / len(gdf) * 100) if "smoothness" in gdf.columns else 0
            surface_pct    = (gdf["surface"].notna().sum()    / len(gdf) * 100) if "surface"    in gdf.columns else 0
            lanes_pct      = (gdf["lanes"].notna().sum()      / len(gdf) * 100) if "lanes"      in gdf.columns else 0
            log(f"  📊 Tag coverage: smoothness={smoothness_pct:.1f}%  surface={surface_pct:.1f}%  lanes={lanes_pct:.1f}%")

            summary.append({
                "city": city["short"], "country": city["country"],
                "tier": city["tier"], "segments": len(gdf),
                "smoothness_pct": round(smoothness_pct, 1),
                "surface_pct":    round(surface_pct, 1),
                "lanes_pct":      round(lanes_pct, 1),
                "status": "success", "time_sec": round(elapsed, 1)
            })
        else:
            summary.append({"city": city["short"], "status": "failed"})

        if i < len(cities):
            log(f"  ⏸️  Waiting 3 seconds before next city...")
            time.sleep(3)

    # Summary
    log(f"\n{'='*60}")
    log(f"📊 COLLECTION SUMMARY")
    log(f"{'='*60}")
    success = [s for s in summary if s["status"] == "success"]
    failed  = [s for s in summary if s["status"] == "failed"]
    skipped = [s for s in summary if s["status"] == "skipped"]

    log(f"✅ Success : {len(success)} cities")
    log(f"⏭️  Skipped : {len(skipped)} cities")
    log(f"❌ Failed  : {len(failed)} cities")

    if success:
        total_segs = sum(s.get("segments", 0) for s in success)
        log(f"\n📍 Total road segments: {total_segs:,}")
        log(f"\n{'City':<15} {'Segments':>10} {'Smoothness':>12} {'Surface':>9} {'Lanes':>7}")
        log("-" * 60)
        for s in success:
            log(f"  {s['city']:<13} {s.get('segments',0):>10,} {s.get('smoothness_pct',0):>10.1f}%  {s.get('surface_pct',0):>7.1f}%  {s.get('lanes_pct',0):>5.1f}%")

    pd.DataFrame(summary).to_csv(os.path.join(DATA_DIR, "collection_summary.csv"), index=False)
    log(f"\n💾 Summary saved → data/collection_summary.csv")
    log(f"\n✅ Step 1 complete! Run Step 2 next:")
    log(f"   python scripts/02_feature_engineering.py")


if __name__ == "__main__":
    collect_all_cities()
