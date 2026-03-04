"""
05_ml_modeling.py
==================
Phase 5: Multi-Class Machine Learning Modeling

Features X: [ndvi, lst_day_celsius, precip_mm, soil_moisture] (raw values)
Target Y:   drought_class_{exp} (0–4 from Phase 4)

Models:
  - Logistic Regression (multinomial)
  - Random Forest
  - XGBoost
  - LightGBM

Experiments: A, B (and C after RF importance extraction)

Split:
  Train: 2015–2018,  Test: 2019
  Stratified 5-fold CV within training period

Metrics per model × experiment:
  Accuracy, Macro-F1, Cohen's Kappa, OvR ROC-AUC
  Per-class Precision, Recall, F1-score
  Confusion matrix

Special:
  After RF on Exp A, compute Experiment C weights from RF importances.
  Re-run Phase 3/4/5 for Experiment C.

Outputs:
  outputs/model_metrics.csv
  outputs/rf_importances.csv
  outputs/figures/confusion_matrices/cm_{model}_{exp}.png
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble      import RandomForestClassifier
from sklearn.metrics       import (
    accuracy_score, f1_score, cohen_kappa_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing   import label_binarize
import xgboost  as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

# Phase modules (importable for the two-pass C workflow)
import importlib

# ─── Helpers ─────────────────────────────────────────────────────────────────

CLASSES      = list(range(cfg.N_CLASSES))          # [0, 1, 2, 3, 4]
CLASS_LABELS = [cfg.DROUGHT_CLASS_LABELS[c] for c in CLASSES]


def get_xy(df: pd.DataFrame, exp: str) -> tuple[np.ndarray, np.ndarray]:
    """Return feature matrix X and target vector y for a given experiment."""
    class_col = f"drought_class_{exp}"
    valid = df[cfg.FEATURE_COLS + [class_col]].dropna()
    X = valid[cfg.FEATURE_COLS].values.astype("float32")
    y = valid[class_col].values.astype("int32")
    return X, y


def build_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
            C=1.0,
            class_weight="balanced",
            random_state=cfg.RANDOM_SEED,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=cfg.RANDOM_SEED,
            n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=cfg.RANDOM_SEED,
            n_jobs=-1,
            verbosity=0,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300,
            num_leaves=63,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=cfg.RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def compute_auc_ovr(model, X_test: np.ndarray, y_test: np.ndarray) -> float:
    """One-vs-Rest ROC-AUC (macro-averaged)."""
    try:
        proba      = model.predict_proba(X_test)
        y_bin      = label_binarize(y_test, classes=CLASSES)
        present    = np.unique(y_test)
        if len(present) < 2:
            return np.nan
        auc = roc_auc_score(
            y_bin[:, [c for c in CLASSES if c in present]],
            proba[:, [c for c in CLASSES if c in present]],
            multi_class="ovr",
            average="macro",
        )
        return float(auc)
    except Exception as e:
        print(f"      AUC computation failed: {e}")
        return np.nan


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    exp: str,
) -> None:
    os.makedirs(cfg.CM_DIR, exist_ok=True)
    cm      = confusion_matrix(y_true, y_pred, labels=CLASSES)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, data, title, fmt in [
        (axes[0], cm,      "Counts",       "d"),
        (axes[1], cm_norm, "Normalized",   ".2f"),
    ]:
        sns.heatmap(
            data,
            annot=True, fmt=fmt, cmap="Blues",
            xticklabels=CLASS_LABELS,
            yticklabels=CLASS_LABELS,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_xlabel("Predicted class", fontsize=10)
        ax.set_ylabel("True class",      fontsize=10)
        ax.set_title(f"{title}: {model_name} | Exp {exp}", fontsize=11)

    exp_label = cfg.WEIGHT_EXPERIMENTS[exp]["label"] if cfg.WEIGHT_EXPERIMENTS.get(exp) else f"Exp {exp}"
    fig.suptitle(
        f"Confusion Matrix — {model_name}\nExperiment {exp}: {exp_label}",
        fontsize=12, fontweight="bold",
    )
    fname   = f"cm_{model_name.replace(' ', '_')}_exp{exp}.png"
    outpath = os.path.join(cfg.CM_DIR, fname)
    fig.savefig(outpath, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    model,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    exp: str,
) -> dict:
    """Train on train, evaluate on test; return metrics dict."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc   = accuracy_score(y_test, y_pred)
    f1    = f1_score(y_test, y_pred, average="macro", zero_division=0)
    kappa = cohen_kappa_score(y_test, y_pred)
    auc   = compute_auc_ovr(model, X_test, y_test)

    print(f"    Acc={acc:.4f}  MacroF1={f1:.4f}  Kappa={kappa:.4f}  AUC={auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=CLASS_LABELS, zero_division=0))

    plot_confusion_matrix(y_test, y_pred, model_name, exp)

    # Per-class metrics (from classification_report dict)
    cr = classification_report(
        y_test, y_pred,
        target_names=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )

    return {
        "experiment"   : exp,
        "model"        : model_name,
        "accuracy"     : acc,
        "macro_f1"     : f1,
        "kappa"        : kappa,
        "roc_auc_ovr"  : auc,
        **{f"precision_class{cls}": cr.get(label, {}).get("precision", np.nan)
           for cls, label in enumerate(CLASS_LABELS)},
        **{f"recall_class{cls}": cr.get(label, {}).get("recall", np.nan)
           for cls, label in enumerate(CLASS_LABELS)},
        **{f"f1_class{cls}": cr.get(label, {}).get("f1-score", np.nan)
           for cls, label in enumerate(CLASS_LABELS)},
    }


def run_cross_validation(
    model,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict:
    """Stratified 5-fold CV on training set."""
    skf    = StratifiedKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_SEED)
    scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1_macro", n_jobs=-1)
    print(f"    CV Macro-F1: {scores.mean():.4f} ± {scores.std():.4f}")
    return {"cv_macro_f1_mean": scores.mean(), "cv_macro_f1_std": scores.std()}


# ─── Main experiment runner ───────────────────────────────────────────────────

def run_experiment(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    exp: str,
) -> list[dict]:
    """Train all models for one experiment. Return list of metric dicts."""
    class_col = f"drought_class_{exp}"
    if class_col not in df_train.columns:
        print(f"  [SKIP] Experiment {exp}: target column '{class_col}' not found.")
        return []

    print(f"\n{'='*60}")
    exp_label = cfg.WEIGHT_EXPERIMENTS[exp]["label"] if cfg.WEIGHT_EXPERIMENTS.get(exp) else f"Experiment {exp}"
    print(f"  EXPERIMENT {exp}: {exp_label}")
    print(f"{'='*60}")

    X_train, y_train = get_xy(df_train, exp)
    X_test,  y_test  = get_xy(df_test,  exp)
    print(f"  X_train={X_train.shape}  X_test={X_test.shape}")
    print(f"  Class distribution (train): {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"  Class distribution (test) : {dict(zip(*np.unique(y_test, return_counts=True)))}")

    models      = build_models()
    results     = []
    rf_model    = None   # keep reference for Phase 6

    for model_name, model in models.items():
        print(f"\n  -- {model_name} --")
        cv_metrics = run_cross_validation(model, model_name, X_train, y_train)

        # Rebuild model (CV consumed it via cross_val_score clones)
        model = build_models()[model_name]
        test_metrics = evaluate_model(
            model, model_name, X_train, y_train, X_test, y_test, exp
        )
        test_metrics.update(cv_metrics)
        results.append(test_metrics)

        # Save each model
        model_dir  = os.path.join(cfg.OUTPUT_DIR, "models")
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f"{model_name.replace(' ', '_')}_exp{exp}.pkl")
        joblib.dump(model, model_path)

        if model_name == "Random Forest":
            rf_model = model

    # Save RF importances for Exp A (used to build Exp C weights)
    if exp == "A" and rf_model is not None:
        imp = pd.DataFrame({
            "feature"   : cfg.FEATURE_COLS,
            "importance": rf_model.feature_importances_,
        }).sort_values("importance", ascending=False)
        imp.to_csv(cfg.RF_IMPORTANCES_PATH, index=False, float_format="%.6f")
        print(f"\n  RF feature importances saved → {cfg.RF_IMPORTANCES_PATH}")
        print(imp.to_string(index=False))

    return results


def compute_exp_c_weights() -> dict:
    """Read RF importances and normalize to sum=1 for Experiment C."""
    imp_df   = pd.read_csv(cfg.RF_IMPORTANCES_PATH)
    # Map feature names → score column names
    weights  = {}
    total_imp = imp_df["importance"].sum()
    for _, row in imp_df.iterrows():
        feat     = row["feature"]
        score_col = cfg.FEATURE_SCORE_MAP.get(feat)
        if score_col:
            weights[score_col] = float(row["importance"]) / total_imp
    # Fill missing score cols with 0
    for sc in cfg.SCORE_COLS:
        weights.setdefault(sc, 0.0)
    return weights


def plot_metric_comparison(metrics_df: pd.DataFrame) -> None:
    """Grouped bar chart: all models × experiments for key metrics."""
    os.makedirs(cfg.FIGURES_DIR, exist_ok=True)
    metrics = ["accuracy", "macro_f1", "kappa", "roc_auc_ovr"]
    titles  = ["Accuracy", "Macro F1-Score", "Cohen's Kappa", "OvR ROC-AUC"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    axes = axes.flatten()

    model_list = metrics_df["model"].unique()
    exp_list   = metrics_df["experiment"].unique()
    x          = np.arange(len(model_list))
    width      = 0.8 / len(exp_list)
    exp_colors = ["#3498db", "#e67e22", "#2ecc71"]

    for ax_idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[ax_idx]
        for i, exp in enumerate(exp_list):
            sub   = metrics_df[metrics_df["experiment"] == exp]
            vals  = [sub[sub["model"] == m][metric].values[0] if len(sub[sub["model"] == m]) > 0 else 0
                     for m in model_list]
            offset = (i - len(exp_list) / 2 + 0.5) * width
            bars   = ax.bar(x + offset, vals, width * 0.9,
                            label=f"Exp {exp}", color=exp_colors[i % len(exp_colors)],
                            edgecolor="white", linewidth=0.8)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=45)

        ax.set_xticks(x)
        ax.set_xticklabels(model_list, rotation=20, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0.2, color="gray", linestyle="--", linewidth=0.6, alpha=0.5)

    fig.suptitle("Model Performance Comparison Across Weighting Experiments",
                 fontsize=13, fontweight="bold")
    out_path = os.path.join(cfg.FIGURES_DIR, "model_performance_comparison.png")
    fig.savefig(out_path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Phase 5] Model comparison plot saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # ── 1. Load labeled data ──────────────────────────────────────────────────
    print("[Phase 5] Loading labeled datasets …")
    df_train = pd.read_csv(cfg.LABELED_TRAIN_PATH, parse_dates=["date"], low_memory=False)
    df_test  = pd.read_csv(cfg.LABELED_TEST_PATH,  parse_dates=["date"], low_memory=False)
    print(f"  Train: {len(df_train):,} rows  |  Test: {len(df_test):,} rows\n")

    all_results = []

    # ── 2. Experiments A and B ────────────────────────────────────────────────
    for exp in ["A", "B"]:
        all_results.extend(run_experiment(df_train, df_test, exp))

    # ── 3. Compute Experiment C weights from RF importances ───────────────────
    print("\n[Phase 5] Computing Experiment C weights from RF importances …")
    weights_c = compute_exp_c_weights()
    print("  Exp C weights:")
    for col, w in weights_c.items():
        print(f"    {col}: {w:.4f}")

    # ── 4. Two-Pass: inject Exp C → rerun Phase 3/4 ───────────────────────────
    print("\n[Phase 5] Running two-pass Exp C: Phase 3 → Phase 4 → Phase 5 …")

    # Load scored data (without class labels for C yet)
    scored_train = pd.read_csv(cfg.SCORED_TRAIN_PATH, parse_dates=["date"], low_memory=False)
    scored_test  = pd.read_csv(cfg.SCORED_TEST_PATH,  parse_dates=["date"], low_memory=False)

    # Phase 3-C
    p3 = importlib.import_module("03_drought_score")   # noqa: F821 (dynamic)
    p3.add_experiment_c(scored_train, scored_test, weights_c)
    scored_train.to_csv(cfg.SCORED_TRAIN_PATH, index=False, float_format="%.6f")
    scored_test.to_csv(cfg.SCORED_TEST_PATH,   index=False, float_format="%.6f")

    # Phase 4-C
    p4 = importlib.import_module("04_drought_class")
    labeled_train = p4.classify_all_experiments(scored_train, ["C"], "TRAIN")
    labeled_test  = p4.classify_all_experiments(scored_test,  ["C"], "TEST")

    # Merge C class back into df_train / df_test (by index alignment)
    df_train["drought_class_C"] = labeled_train["drought_class_C"].values
    df_test["drought_class_C"]  = labeled_test["drought_class_C"].values
    df_train.to_csv(cfg.LABELED_TRAIN_PATH, index=False, float_format="%.6f")
    df_test.to_csv(cfg.LABELED_TEST_PATH,   index=False, float_format="%.6f")

    # Update config with C weights (in-memory)
    cfg.WEIGHT_EXPERIMENTS["C"] = {**weights_c, "label": "RF Importance Weights"}

    # Phase 5-C
    all_results.extend(run_experiment(df_train, df_test, "C"))

    # ── 5. Save metrics ───────────────────────────────────────────────────────
    metrics_df = pd.DataFrame(all_results)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    metrics_df.to_csv(cfg.MODEL_METRICS_PATH, index=False, float_format="%.6f")
    print(f"\n[Phase 5] Metrics saved → {cfg.MODEL_METRICS_PATH}")

    # ── 6. Print summary table ────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("  PHASE 5 — MODEL PERFORMANCE SUMMARY TABLE")
    print("=" * 90)
    summary_cols = ["experiment", "model", "accuracy", "macro_f1", "kappa", "roc_auc_ovr",
                    "cv_macro_f1_mean", "cv_macro_f1_std"]
    print(metrics_df[summary_cols].sort_values(["experiment", "macro_f1"], ascending=[True, False])
          .to_string(index=False, float_format="{:.4f}".format))
    print("=" * 90)

    # ── 7. Comparison plot ────────────────────────────────────────────────────
    plot_metric_comparison(metrics_df)

    print("\n[Phase 5] COMPLETE ✓\n")
