# Methodology Notes — Agricultural Drought Risk Classification

## Section 3: Methodology

### 3.1 Overview

This study presents a novel, fully data-driven multi-class agricultural drought risk classification framework based on Multi-Criteria Decision Analysis (MCDA) principles applied to satellite remote sensing data. Unlike conventional drought monitoring approaches that rely on meteorological station networks or long historical baselines for anomaly computation (e.g., SPI, SPEI, PDSI), the proposed method derives drought risk directly from the physical data range of multi-spectral indicators observed across the study area during a defined reference period.

The methodological framework consists of seven sequential phases: (I) data range identification, (II) interval-based stress classification, (III) weighted multi-index drought score computation, (IV) drought risk class generation, (V) supervised machine learning classification, (VI) explainable AI analysis, and (VII) spatial–temporal validation.

---

### 3.2 Dataset and Study Area

Monthly satellite-derived observations were obtained from Google Earth Engine (GEE) for the period January 2015 – December 2019 at pixel level. Four biophysical indicators were selected based on their established role in characterizing agricultural drought:

| Indicator | Source | Physical Relevance |
|---|---|---|
| NDVI | MODIS MOD13A3 | Vegetation greenness; proxy for crop water stress |
| LST | MODIS MOD11A2 | Surface thermal emission; elevated LST indicates evaporative stress |
| Precipitation | CHIRPS v2.0 | Atmospheric water input; primary drought trigger |
| Soil Moisture | SMAP L3 | Root-zone water availability; direct crop stress indicator |

The dataset comprises **N** pixel-month observations across the study domain. Missing soil moisture values (coded as −9999) were replaced with `NaN` and assigned a neutral stress score (Moderate = 2) to preserve spatial coverage while avoiding spurious influence.

---

### 3.3 Phase I — Data Range Identification

**Objective**: Establish feature-specific data ranges from training observations only (2015–2018), without reference to any external climatological baselines.

For each indicator *f* ∈ {NDVI, LST, Precipitation, Soil Moisture}, let *P_m* denote the set of all pixel observations in month *m*, and *M_train* the set of all months within the training period:

$$\text{Monthly\_Min}_{f,m} = \min_{p \in P_m} x_{f,p,m}$$

$$\text{Monthly\_Max}_{f,m} = \max_{p \in P_m} x_{f,p,m}$$

$$\text{Monthly\_Mean}_{f,m} = \frac{1}{|P_m|} \sum_{p \in P_m} x_{f,p,m}$$

The **global range** is then defined as:

$$\text{Global\_Min}_f = \min_{m \in M_{train}} \text{Monthly\_Min}_{f,m}$$

$$\text{Global\_Max}_f = \max_{m \in M_{train}} \text{Monthly\_Max}_{f,m}$$

$$\text{General\_Range}_f = [\text{Global\_Min}_f,\ \text{Global\_Max}_f]$$

The **interval width** for class *k* (k = 0, …, 4) is:

$$\Delta_f = \frac{\text{Global\_Max}_f - \text{Global\_Min}_f}{5}$$

with class boundaries:

$$B_{f,k} = \text{Global\_Min}_f + k \cdot \Delta_f, \quad k = 0, 1, \ldots, 5$$

This approach ensures that the classification reflects the actual data envelope observed across the study region and training period, rather than climatological norms which may be unavailable or unreliable in arid regions.

---

### 3.4 Phase II — Interval-based Stress Classification

Each pixel-level observation is assigned a **drought stress score** *S_f* ∈ {0, 1, 2, 3, 4} through equal-interval binning:

$$\text{bin}_{f}(x) = \min\left(\left\lfloor \frac{x - B_{f,0}}{\Delta_f} \right\rfloor,\ 4\right), \quad x \in [B_{f,0}, B_{f,5}]$$

Values outside the training range are clipped to [B_{f,0}, B_{f,5}] before binning.

Stress scores are assigned accounting for the physical direction of each indicator:

| Indicator | Direction | Score Assignment | Justification |
|---|---|---|---|
| NDVI | Inverted | S = 4 − bin | Low NDVI → vegetation loss → drought stress |
| LST | Direct | S = bin | High LST → evaporative stress → drought |
| Precipitation | Inverted | S = 4 − bin | Low precipitation → water deficit → drought |
| Soil Moisture | Inverted | S = 4 − bin | Low soil water → crop stress → drought |

Thus, for inverted indicators: S = 4 − bin(x), and for direct indicators: S = bin(x). This yields:

- **Score 4**: No Stress — Optimal conditions for vegetation
- **Score 3**: Low Stress — Slightly sub-optimal conditions
- **Score 2**: Moderate Stress — Noticeable water deficit
- **Score 1**: High Stress — Severe drought conditions
- **Score 0**: Extreme Stress — Critical drought; threshold of crop failure

The same boundaries *B_{f,k}* derived from the 2015–2018 training period are applied unchanged to the 2019 test observations, strictly preventing data leakage.

---

### 3.5 Phase III — Multi-Index Drought Score

The per-pixel drought condition index is computed as a weighted linear combination of individual stress scores:

$$D_{p,t} = \sum_{f} w_f \cdot S_{f,p,t}$$

where *w_f* are experiment-specific weights satisfying Σ*w_f* = 1. Three weighting scenarios were evaluated:

**Experiment A — Equal Weights (baseline)**:
$$w_{NDVI} = w_{LST} = w_{Precip} = w_{Soil} = 0.25$$

**Experiment B — NDVI-Weighted** (emphasizing vegetation response):
$$w_{NDVI}=0.40,\quad w_{LST}=0.25,\quad w_{Precip}=0.20,\quad w_{Soil}=0.15$$

**Experiment C — Random Forest Importance Weights** (data-driven):
$$w_f = \frac{\hat{I}_f}{\sum_{f'} \hat{I}_{f'}}$$

where $\hat{I}_f$ are mean impurity-decrease feature importances from the Random Forest trained on Experiment A labels. This two-pass design links label generation to learned feature relevance without supervising the label definition itself.

The raw score is min-max normalized using **training data statistics only**:

$$D^*_{p,t} = \frac{D_{p,t} - D^{train}_{min}}{D^{train}_{max} - D^{train}_{min}} \in [0, 1]$$

A higher normalized score (*D\** → 1) indicates favorable conditions (no drought), while a lower score (*D\** → 0) indicates extreme drought stress.

---

### 3.6 Phase IV — Drought Risk Class Generation

The normalized drought score is partitioned into five equal intervals, yielding categorical drought risk classes:

| Score Range | Class | Label |
|---|---|---|
| [0.8, 1.0] | 0 | No Risk |
| [0.6, 0.8) | 1 | Low Risk |
| [0.4, 0.6) | 2 | Medium Risk |
| [0.2, 0.4) | 3 | High Risk |
| [0.0, 0.2) | 4 | Extreme Risk |

Equal-interval division was deliberately chosen over quantile-based partitioning to preserve the physical meaning of drought severity thresholds and avoid artificially balanced classes.

---

### 3.7 Phase V — Machine Learning Classification

Four supervised multi-class classifiers were trained using raw indicator values as input features and the Phase IV drought class as target:

1. **Multinomial Logistic Regression** — linear baseline
2. **Random Forest** (300 trees, balanced class weights) — ensemble baseline
3. **XGBoost** (300 estimators, max_depth=6) — gradient boosting
4. **LightGBM** (300 estimators, num_leaves=63) — efficient gradient boosting

**Temporal train/test split**: Training on 2015–2018, testing on 2019, ensuring that the model learns a stable drought–indicator relationship while being evaluated on an entirely independent year.

**Cross-validation**: Stratified 5-fold CV within the training period was used to assess model generalization and stability, reporting mean ± standard deviation of macro F1-score.

**Evaluation metrics**:
- Overall accuracy
- Macro-averaged F1-score (equal class weight; appropriate for potentially imbalanced data)
- Cohen's κ (agreement beyond chance)
- One-vs-Rest ROC-AUC (macro-averaged; class separability)
- Per-class Precision, Recall, F1 (diagnostic detail)

---

### 3.8 Phase VI — Explainable AI (SHAP)

SHAP (SHapley Additive exPlanations) TreeExplainer was applied to the best-performing model on the 2019 test set. SHAP decomposes each prediction into additive feature contributions:

$$f(x) = \phi_0 + \sum_{j=1}^{4} \phi_j(x_j)$$

where *φ_j* is the Shapley value for feature *j* — the marginal contribution of that feature averaged over all possible feature orderings.

Analyses conducted:
1. **Global importance**: Mean |SHAP| per feature, averaged across classes
2. **Class-wise attribution**: Mean |SHAP| per feature for each drought risk class
3. **Dependence plots**: SHAP(NDVI) vs. LST; SHAP(Precipitation) vs. Soil Moisture
4. **Waterfall plots**: Individual pixel-level explanations for representative samples

---

### 3.9 Phase VII — Spatial–Temporal Validation

In the absence of independent ground-truth drought maps, indirect validation was performed through:

1. **Temporal drought progression**: Monthly class distribution over 2015–2019, assessing consistency with known seasonal dry periods
2. **Inter-annual comparison**: Annual fraction of High/Extreme Risk pixels, compared against reported drought events in the literature
3. **Spatial consistency**: Drought risk patterns examined for spatial coherence with climatic and ecological gradients
4. **Weight sensitivity**: Performance of three weighting experiments compared to quantify label sensitivity to subjective weight choices

---

### 3.10 Limitations

1. **Equal-interval classification** may produce imbalanced class distributions when raw indicator values are not uniformly distributed across the defined range.
2. **Missing soil moisture** values (-9999) are assigned a neutral stress score, which may underestimate crop stress in heavily masked regions.
3. **Self-generated labels**: Ground truth is derived from the same data used for ML training. While carefully separated by temporal split, this circular dependency should be acknowledged in interpretation.
4. **Single-region generalization**: Data range boundaries are region-specific; the model is not directly transferable to regions with substantially different climate dynamics without re-calibration.
5. **Equal-interval score normalization** implicitly assumes the score space is uniformly occupied — an assumption that may be violated in extreme drought/wet years.

---

### 3.11 Comparison to Single-Index Approaches

Single-index approaches (NDVI-only drought monitoring, Vegetation Condition Index) are simpler but vulnerable to confounding factors: high LST may indicate drought even when NDVI remains green due to deep-rooted vegetation. Conversely, low NDVI in arid regions may reflect bare soil rather than drought. The multi-index overlay framework mitigates these individual limitations by requiring corroborating signals across multiple complementary physical domains (radiation, thermal, hydrology, vegetation).
