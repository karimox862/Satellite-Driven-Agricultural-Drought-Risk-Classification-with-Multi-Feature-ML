# Agricultural Drought Risk Classification System

A **publication-quality**, fully data-driven agricultural drought risk assessment system using monthly satellite remote sensing data (2015–2019). Implements a **Multi-Criteria Decision Analysis (MCDA) inspired** Multi-Index Overlay methodology — no meteorological station indices, no SPI/SPEI, no anomaly-based methods.

---

## Scientific Rationale

Traditional drought indices (SPI, SPEI) require long meteorological records and station networks. This system bypasses that limitation by combining four independent satellite-derived indicators through a physically-grounded, data-range-based classification framework — making it deployable in ungauged or data-sparse regions.

---

## Dataset

| Column | Description |
|---|---|
| `pixel_id` | Unique spatial pixel identifier |
| `date` | Monthly date (YYYY-MM-DD) |
| `lon`, `lat` | Pixel centroid coordinates |
| `ndvi` | Normalized Difference Vegetation Index |
| `lst_day_celsius` | Land Surface Temperature (°C) |
| `precip_mm` | Monthly precipitation (mm) |
| `soil_moisture` | Volumetric soil moisture (−9999 = nodata) |

**Time range**: 2015–2019 (monthly)  
**Train period**: 2015–2018 | **Test period**: 2019

---

## Project Structure

```
agent2/
├── gee_merged_2015_2019.csv          ← Raw input data
├── config.py                          ← Global configuration
├── requirements.txt                   ← Python dependencies
├── 01_data_range_identification.py    ← Phase 1: Global range stats
├── 02_range_classification.py         ← Phase 2: Stress scores
├── 03_drought_score.py                ← Phase 3: Weighted drought score
├── 04_drought_class.py                ← Phase 4: 5-class labeling
├── 05_ml_modeling.py                  ← Phase 5: ML (LR/RF/XGB/LGBM)
├── 06_shap_analysis.py                ← Phase 6: SHAP explainability
├── 07_visualization.py                ← Phase 7: Maps & charts
├── run_pipeline.py                    ← Master pipeline runner
├── methodology_notes.md               ← Journal-style methodology
└── outputs/
    ├── range_stats.csv
    ├── scored_train.csv / scored_test.csv
    ├── labeled_train.csv / labeled_test.csv
    ├── model_metrics.csv
    ├── rf_importances.csv
    ├── shap_values.pkl
    ├── models/                        ← Saved .pkl model files
    └── figures/
        ├── stress_maps/
        ├── drought_maps/
        ├── confusion_matrices/
        ├── shap_plots/
        └── validation/
```

---

## Reproduction

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run entire pipeline
```bash
python run_pipeline.py
```

### 3. Run selected phases
```bash
python run_pipeline.py --phases 1 2 3 4     # Label generation only
python run_pipeline.py --phases 5            # ML modeling only
python run_pipeline.py --skip-shap           # All phases except SHAP
```

### 4. Individual phases
```bash
python 01_data_range_identification.py  # → outputs/range_stats.csv
python 02_range_classification.py       # → scored_train/test.csv
python 03_drought_score.py              # → adds score columns
python 04_drought_class.py              # → labeled_train/test.csv
python 05_ml_modeling.py                # → model_metrics.csv + models/
python 06_shap_analysis.py              # → shap_plots/
python 07_visualization.py              # → all figures
```

---

## Methodology Overview

### Phase 1 — Data Range Identification
Computes global feature ranges using **training data only** (2015–2018):
- Groups data by calendar month
- Derives `Global_Min` and `Global_Max` per feature
- Generates 5 equal-width class boundaries

### Phase 2 — Stress Score Classification
Converts raw values → stress scores (0–4):
| Feature | Direction | Score 4 | Score 0 |
|---|---|---|---|
| NDVI | Inverted | High vegetation | Bare/dead vegetation |
| LST | Direct | Cool surface | Hot surface |
| Precipitation | Inverted | High rainfall | No rainfall |
| Soil Moisture | Inverted | Saturated soil | Dry soil |

### Phase 3 — Multi-Index Drought Score
Three weighting experiments:
- **Exp A**: Equal (0.25 each)
- **Exp B**: NDVI-weighted (0.40 / 0.25 / 0.20 / 0.15)
- **Exp C**: RF importance-based (data-driven, computed in Phase 5)

### Phase 4 — Drought Class Generation
Normalized score [0,1] → 5 equal-interval drought classes:
| Score | Class | Risk Level |
|---|---|---|
| [0.8, 1.0] | 0 | No Risk |
| [0.6, 0.8) | 1 | Low Risk |
| [0.4, 0.6) | 2 | Medium Risk |
| [0.2, 0.4) | 3 | High Risk |
| [0.0, 0.2) | 4 | Extreme Risk |

### Phase 5 — Machine Learning
| Model | Notes |
|---|---|
| Logistic Regression | Multinomial, balanced classes, max_iter=2000 |
| Random Forest | 300 trees, balanced, n_jobs=-1 |
| XGBoost | 300 estimators, max_depth=6 |
| LightGBM | 300 estimators, num_leaves=63 |

5-fold stratified CV within training, evaluated on 2019 test set.

### Phase 6 — SHAP Analysis
TreeExplainer on best model (RF or XGBoost):
- Global feature importance
- Class-wise attribution
- Dependence plots (NDVI×LST, Precip×Soil)
- Waterfall examples per class

### Phase 7 — Validation & Visualization
- 12 monthly drought maps (2019)
- Feature stress score maps (Jan/Jul 2019)
- Temporal drought progression 2015–2019
- Inter-annual comparison plots
- Performance heatmap and experiment comparison

---

## Anti-Leakage Policy

All thresholds (range boundaries, score normalization min/max) are derived **exclusively from the 2015–2018 training period** and applied identically to the 2019 test set. No test data statistics enter the labeling or normalization pipeline.

---

## Key Outputs

| File | Description |
|---|---|
| `outputs/range_stats.csv` | Global min/max/boundaries per feature |
| `outputs/model_metrics.csv` | Full performance table (all models × experiments) |
| `outputs/rf_importances.csv` | RF feature importance (used for Exp C) |
| `outputs/figures/drought_maps/` | Monthly 2019 drought risk maps |
| `outputs/figures/shap_plots/` | Global + class-wise SHAP explanations |
| `outputs/figures/performance_heatmap.png` | Model performance heatmap |

---

## Citation

If you use this system in your research, please cite it as:

> *Agricultural Drought Risk Classification using Multi-Index Overlay and Machine Learning on Satellite Remote Sensing Data*, PhD Research, 2026.
