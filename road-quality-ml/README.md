# 🇮🇳 Indian Road Quality Prediction — ML Project
### Built on top of GeoRoadMetrics | Powered by AutoGluon

A machine learning project that predicts road quality (**Good / Fair / Poor**) for Indian roads using OpenStreetMap data and AutoGluon for automated model selection.

---

## 📁 Project Structure

```
indian-road-quality-ml/
│
├── data/
│   ├── cities_list.json              # 25 Indian cities
│   ├── osm_cache/                    # Auto-cached OSM downloads
│   ├── raw/                          # Raw GeoJSON per city
│   └── processed/                    # Features + labels CSV
│
├── scripts/
│   ├── 01_collect_osm_data.py        # Download road data (OSMnx)
│   ├── 02_feature_engineering.py     # Extract ML features
│   ├── 03_label_generation.py        # Generate quality labels
│   ├── 04_train_autogluon.py         # Train AutoGluon models
│   ├── 05_evaluate_model.py          # Evaluate + save charts
│   └── 06_predict_and_map.py         # Color-coded road map
│
├── models/
│   └── road_quality_autogluon/       # Saved AutoGluon models
│
├── outputs/
│   ├── leaderboard.csv               # AutoGluon model ranking
│   ├── classification_report.csv     # Precision/Recall/F1
│   ├── confusion_matrix.png          # Confusion matrix chart
│   ├── feature_importance.png        # Top features chart
│   ├── feature_importance.csv
│   ├── quality_by_city.png           # City quality distribution
│   └── maps/
│       └── <city>_quality_map.html   # 🟢🟡🔴 Interactive maps
│
├── notebooks/                        # Jupyter notebooks
├── requirements.txt
├── run_pipeline.py                   # 🚀 Run all steps
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Note**: AutoGluon installation may take a few minutes.
> ```bash
> pip install autogluon.tabular
> ```

### 2. Run Full Pipeline
```bash
python run_pipeline.py
```

### 3. Run Individual Steps
```bash
python run_pipeline.py --step 1   # Collect data
python run_pipeline.py --step 2   # Engineer features
python run_pipeline.py --step 3   # Generate labels
python run_pipeline.py --step 4   # Train AutoGluon
python run_pipeline.py --step 5   # Evaluate model
python run_pipeline.py --step 6   # Generate map
```

### 4. Generate Map for a Specific City
```bash
python scripts/06_predict_and_map.py --city Mumbai
python scripts/06_predict_and_map.py --city Delhi
python scripts/06_predict_and_map.py --all    # All 25 cities
```

---

## 🔬 ML Pipeline Overview

```
OSM Data (25 Indian Cities)
        ↓
Feature Engineering (13 features per road)
        ↓
Label Generation (Good / Fair / Poor)
        ↓
AutoGluon TabularPredictor
  ├── LightGBM
  ├── XGBoost
  ├── CatBoost
  ├── Random Forest
  ├── Extra Trees
  ├── Neural Net (FastAI)
  └── WeightedEnsemble ← Best model
        ↓
Evaluation (F1, Accuracy, Confusion Matrix)
        ↓
Color-Coded Interactive Map (Folium)
```

---

## 📊 Features Used (13 Features)

| Feature | Type | Description |
|---------|------|-------------|
| `highway_type` | Categorical | motorway / primary / residential etc. |
| `highway_rank` | Ordinal (0-9) | Road importance rank |
| `lanes_filled` | Numeric | Number of lanes (estimated if missing) |
| `width_estimated` | Numeric | Road width in meters |
| `road_length_m` | Numeric | Segment length in meters |
| `surface_type` | Categorical | asphalt / concrete / unpaved etc. |
| `surface_quality` | Ordinal (0-5) | Surface material quality score |
| `has_surface_tag` | Binary | Whether surface tag exists in OSM |
| `maxspeed_kmh` | Numeric | Speed limit (km/h) |
| `is_oneway` | Binary | One-way road |
| `has_streetlight` | Binary | Streetlight present |
| `is_national_highway` | Binary | NH-prefixed road |
| `is_state_highway` | Binary | SH-prefixed road |
| `city` | Categorical | City name |

---

## 🏷️ Label Generation Strategy

Labels are generated using a **3-priority system**:

1. **OSM Smoothness Tag** (if available) — Most reliable
2. **OSM Surface Tag** → Surface quality score → Label
3. **Domain Knowledge Rules** (Indian road standards):
   - National Highways (4-lane+) → `Good`
   - State Highways → `Fair`
   - Motorway / Trunk → `Good`
   - Residential (dirt/gravel surface) → `Poor`
   - Unclassified / Tracks → `Poor`

---

## 🤖 AutoGluon Configuration

```python
predictor = TabularPredictor(
    label='road_quality',
    eval_metric='f1_macro',
    problem_type='multiclass'
).fit(
    train_data,
    presets='best_quality',
    time_limit=3600,
    num_bag_folds=5,
    num_stack_levels=2
)
```

### Expected Leaderboard Output
```
                model   score_val   fit_time
  WeightedEnsemble    0.847       1820
        LightGBM_2    0.831        245
          CatBoost    0.828        312
           XGBoost    0.821        198
      RandomForest    0.804        156
   NeuralNetFastAI    0.809        892
```

---

## 🗺️ Map Output

The final output is a color-coded interactive HTML map:

- 🟢 **Green** → Good quality roads (National Highways, well-maintained)
- 🟡 **Yellow / Amber** → Fair quality roads (State Highways, city arterials)
- 🔴 **Red** → Poor quality roads (rural, residential, unpaved)

**Click any road** on the map to see:
- Road name
- Highway type
- Predicted quality

---

## 🏙️ Cities Covered (25 Indian Cities)

**Tier 1 — Metro Cities:**
Mumbai, Delhi, Bengaluru, Hyderabad, Chennai, Kolkata, Pune, Ahmedabad

**Tier 2 — Tier-2 Cities:**
Jaipur, Surat, Lucknow, Kanpur, Nagpur, Patna, Indore, Bhopal, Nashik, Vadodara, Coimbatore, Agra

**Tier 3 — Other Cities:**
Varanasi, Amritsar, Visakhapatnam, Kochi, Guwahati

---

## 📈 Expected Results

| Metric | Expected Value |
|--------|---------------|
| Accuracy | 80-87% |
| F1 Score (macro) | 0.78-0.85 |
| Best Model | WeightedEnsemble (AutoGluon) |
| Training Time | 30-60 minutes |
| Dataset Size | ~50,000-80,000 roads |

---

## 🔧 Technical Stack

- **Data Source**: OpenStreetMap via OSMnx
- **ML Framework**: AutoGluon TabularPredictor
- **Features**: GeoPandas, Shapely, Pandas, NumPy
- **Visualization**: Folium, Matplotlib, Seaborn
- **Language**: Python 3.12

---

## 📋 Data Source

© OpenStreetMap contributors (ODbL license)  
Data provided by [OpenStreetMap](https://www.openstreetmap.org) and the Overpass API.

---

## 👤 Author

**Dev Patel**  
Indian Road Quality ML — An extension of GeoRoadMetrics
