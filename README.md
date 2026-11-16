# GeoRoadMetrics

**Geospatial road-surface quantification and road-condition prediction from OpenStreetMap data.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-research%20prototype-orange.svg)

GeoRoadMetrics has two parts. It turns OpenStreetMap road centerlines into physical surface-area estimates, and it trains models that classify road segments as Good, Fair or Poor.

```
GeoRoadMetrics/
├── project-moto/      Phase 1: road width inference, UTM projection, buffering, area metrics (CLI)
└── road-quality-ml/   Phase 2: feature engineering, weak-supervision labels, XGBoost/LightGBM/LR, Streamlit app
```

---

## Phase 1: `project-moto`, road surface area

Road networks in OpenStreetMap are one-dimensional lines, so they carry no physical area. This module estimates it.

1. **Ingest.** It downloads a network with OSMnx by place name, bounding box, or point plus radius, and caches the responses on disk.
2. **Width inference.** It uses the explicit `width` tag first, then `lanes × 3.5 m`, then a default per highway class (`road_geometry.py`).
3. **Metric projection.** It picks the UTM zone from the network centroid, so buffering and area are computed in metres, not degrees.
4. **Buffer and dissolve.** It buffers each centerline by half its width, then dissolves the polygons so intersections are not counted twice.
5. **Report.** It outputs total area, coverage percentage, road density and per-type breakdowns. The outputs are GeoJSON, CSV, JSON, PNG dashboards and an interactive Folium map.

```bash
cd project-moto
pip install -r requirements.txt
python main.py --place "Vadodara, Gujarat, India" --output outputs/vadodara
python main.py --point 22.30,73.18,5000
```

Example results are in `project-moto/results/changa/`: 4,517 segments and 6.09 km² of road surface.

**Assumptions and limits.** The buffer is symmetric around the centerline. Widths are heuristic, and shoulders, medians and sidewalks are ignored. The estimates have not been validated against cadastral or imagery-derived ground truth, so treat the outputs as estimates with stated assumptions.

---

## Phase 2: `road-quality-ml`, road-condition classification

The pipeline is six file-mediated stages. It is run by `run_pipeline.py` or step by step.

| Step | Script | What it does |
|---|---|---|
| 1 | `01_collect_osm_data.py` | Downloads road networks for Berlin, Amsterdam and Vienna (2,110,297 segments) |
| 2 | `02_feature_engineering.py` | Builds 13 features. Reads GeoJSON with `json`, because GeoPandas/OGR silently drops list-valued OSM tags |
| 3 | `03_label_generation.py` | Weak-supervision cascade: `smoothness` tag (30.1%) → `surface` tag (25.3%) → infrastructure rules (44.6%) |
| 4 | `04_train_model.py` | Trains XGBoost, LightGBM and Logistic Regression on a 150K stratified subsample |
| 5 | `05_evaluate_model.py` | Report, confusion matrix, feature importance |
| 6 | `06_predict_and_map.py` | Folium maps of predicted condition |

`app.py` is a Streamlit dashboard for model comparison and single-segment prediction.

### Results (30,000-segment held-out split)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| XGBoost | 0.8587 | 0.8308 |
| LightGBM | 0.8431 | 0.8106 |
| Logistic Regression | 0.8365 | 0.7987 |

XGBoost recall by class: Poor 0.97, Fair 0.79, Good 0.62. Precision on Good is 0.99.

### Limitations

Please read these before relying on the numbers.

- **The labels are weak, not measured.** 44.6% of labels come from hand-written rules over the same features the models see, so part of the task is re-learning those rules. Scores measure agreement with the weak labels, not true road quality.
- **Leakage is only partly controlled.** The `surface_*` features are excluded, but `smoothness_score` and `has_smoothness_tag` are still inputs while the smoothness tag generates 30% of the labels.
- **Evaluation is a single random 80/20 split** on spatially autocorrelated data, with no spatial block cross-validation, no leave-one-city-out test and no confidence intervals. Expect optimistic estimates.
- **Class weighting is uneven.** LightGBM and Logistic Regression use balanced class weights; XGBoost does not.
- **Training data is European only.** The original target was Indian cities, but their OSM `smoothness` and `surface` tags are too sparse to supervise on. Transfer to those cities has not been tested.
- **Importance is split-count based**, which is biased toward continuous features such as `road_length_m`.

### Data

Raw GeoJSON, the OSM cache and the large intermediate CSVs are not in the repository because of size. Re-create them with steps 1–3. The trained models (`road-quality-ml/models/`, a few MB) are included so the app can run. The pickles require compatible `scikit-learn`, `xgboost` and `lightgbm` versions, and you should only load pickles you trust.

```bash
cd road-quality-ml
pip install -r requirements.txt
python run_pipeline.py          # or run scripts/01 … 06 individually
streamlit run app.py
```

---

## Roadmap

- Drop the label-derived features and evaluate with leave-one-city-out and spatially blocked CV.
- Add a hand-labelled gold set and a rules-only baseline.
- Use road-network topology (graph models) and imagery as a second modality.
- Validate the Phase 1 area estimates against an independent source.

## License

MIT, see [LICENSE](LICENSE).

## Author

Dev Patel
