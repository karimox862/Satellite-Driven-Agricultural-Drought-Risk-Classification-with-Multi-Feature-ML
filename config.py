"""
config.py — Global Configuration for Agricultural Drought Risk Classification System
=====================================================================================
Authors: PhD Research Pipeline
Date: 2026
"""

import os

# ============================================================
#  PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "gee_merged_2015_2019.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Sub-output directories
FIGURES_DIR       = os.path.join(OUTPUT_DIR, "figures")
STRESS_MAPS_DIR   = os.path.join(FIGURES_DIR, "stress_maps")
DROUGHT_MAPS_DIR  = os.path.join(FIGURES_DIR, "drought_maps")
CM_DIR            = os.path.join(FIGURES_DIR, "confusion_matrices")
SHAP_DIR          = os.path.join(FIGURES_DIR, "shap_plots")
VALIDATION_DIR    = os.path.join(FIGURES_DIR, "validation")

# Output files
RANGE_STATS_PATH      = os.path.join(OUTPUT_DIR, "range_stats.csv")
SCORED_TRAIN_PATH     = os.path.join(OUTPUT_DIR, "scored_train.csv")
SCORED_TEST_PATH      = os.path.join(OUTPUT_DIR, "scored_test.csv")
LABELED_TRAIN_PATH    = os.path.join(OUTPUT_DIR, "labeled_train.csv")
LABELED_TEST_PATH     = os.path.join(OUTPUT_DIR, "labeled_test.csv")
MODEL_METRICS_PATH    = os.path.join(OUTPUT_DIR, "model_metrics.csv")
RF_IMPORTANCES_PATH   = os.path.join(OUTPUT_DIR, "rf_importances.csv")

# ============================================================
#  DATA DEFINITIONS
# ============================================================
NODATA_VALUE = -9999

# Columns used as raw features for ML
FEATURE_COLS = ["ndvi", "lst_day_celsius", "precip_mm", "soil_moisture"]

# Columns to ignore (anomaly / pre-existing labels)
IGNORE_COLS  = ["ndvi_anomaly_zscore", "ndvi_3m_mean", "ndvi_slope", "drought_label"]

# Score columns produced in Phase 2
SCORE_COLS   = ["ndvi_score", "lst_score", "precip_score", "soil_score"]

# Mapping: feature → score column
FEATURE_SCORE_MAP = {
    "ndvi"           : "ndvi_score",
    "lst_day_celsius": "lst_score",
    "precip_mm"      : "precip_score",
    "soil_moisture"  : "soil_score",
}

# ============================================================
#  TEMPORAL SPLIT
# ============================================================
TRAIN_YEARS = [2015, 2016, 2017, 2018]
TEST_YEARS  = [2019]

# ============================================================
#  STRESS SCORING
# ============================================================
# For each feature: does HIGH raw value → HIGH drought stress?
# True  = direct   (high value = high stress, e.g. LST)
# False = inverted  (low value  = high stress, e.g. NDVI, Precip, Soil)
STRESS_DIRECTION = {
    "ndvi"           : False,   # Low NDVI = high drought stress
    "lst_day_celsius": True,    # High LST = high drought stress
    "precip_mm"      : False,   # Low precip = high drought stress
    "soil_moisture"  : False,   # Low soil moisture = high drought stress
}

# Number of stress classes
N_CLASSES = 3  # 0 = Extreme Stress, 4 = No Stress

# Fallback stress score for missing soil_moisture (Moderate)
MISSING_STRESS_SCORE = 2

# ============================================================
#  DROUGHT RISK CLASSES
# ============================================================
# Final drought risk classes (derived from normalized score 0–1)
# Low score ↔ low weighted stress ↔ severe drought
DROUGHT_CLASS_LABELS = {
    0: "Low Risk",
    1: "Medium Risk",
    2: "High Risk"
}

# Class colors for plotting (0=No Risk green → 4=Extreme Risk deep red)
DROUGHT_CLASS_COLORS = {
    0: "#00FF00",   # Low
    1: "#FFFF00",   # Medium
    2: "#FF0000"    # High
}

# ============================================================
#  WEIGHTING EXPERIMENTS
# ============================================================
# Feature order matches SCORE_COLS = [ndvi_score, lst_score, precip_score, soil_score]
WEIGHT_EXPERIMENTS = {
    "A": {
        "ndvi_score"   : 0.25,
        "lst_score"    : 0.25,
        "precip_score" : 0.25,
        "soil_score"   : 0.25,
        "label"        : "Equal Weights",
    },
    "B": {
        "ndvi_score"   : 0.40,
        "lst_score"    : 0.25,
        "precip_score" : 0.20,
        "soil_score"   : 0.15,
        "label"        : "NDVI-Weighted",
    },
    # Experiment C weights are computed dynamically in Phase 5 (RF importances)
    "C": None,
}

# ============================================================
#  MACHINE LEARNING
# ============================================================
RANDOM_SEED = 42
CV_FOLDS    = 5

MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "LightGBM",
]

# ============================================================
#  VISUALIZATION
# ============================================================
DPI = 150          # publication quality (reduce to 100 for speed)
FIGSIZE_MAP    = (14, 7)
FIGSIZE_SMALL  = (10, 6)
FIGSIZE_WIDE   = (16, 8)

FONT_FAMILY    = "DejaVu Sans"
CMAP_DROUGHT   = "RdYlGn_r"   # Red = high risk, Green = low risk
CMAP_SCORE     = "RdYlGn"
