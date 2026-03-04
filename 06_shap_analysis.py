"""
06_shap_analysis.py
====================
Phase 6: Explainable AI — SHAP Analysis

Uses the best-performing model (Random Forest or XGBoost on best experiment)
to compute SHAP values and generate publication-quality interpretation plots.

Analyses:
  1. Global feature importance (beeswarm/summary plot)
  2. Class-wise mean |SHAP| bar chart (4 features × 5 classes)
  3. SHAP dependence plots with interaction (NDVI vs LST)
  4. SHAP force plots for 3 representative pixels:
       - Class 0 (No Risk), Class 2 (Medium), Class 4 (Extreme)
  5. Physical interpretation summary

Inputs:
  outputs/models/Random_Forest_expA.pkl  (or best model)
  outputs/labeled_test.csv

Outputs:
  outputs/figures/shap_plots/*.png
  outputs/shap_values.pkl
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import shap

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

FEATURE_DISPLAY = ["NDVI", "LST (°C)", "Precipitation (mm)", "Soil Moisture"]


# ─────────────────────────────────────────────────────────────────────────────
def load_best_model(experiment: str = "A"):
    """Load the best model for SHAP analysis."""
    # Try RF first (tree explainer fast), then XGBoost
    for model_name in ["Random_Forest", "XGBoost"]:
        path = os.path.join(
            cfg.OUTPUT_DIR, "models", f"{model_name}_exp{experiment}.pkl"
        )
        if os.path.exists(path):
            model = joblib.load(path)
            print(f"[Phase 6] Loaded model: {model_name} (Exp {experiment}) from {path}")
            return model, model_name
    raise FileNotFoundError("No trained model found. Run Phase 5 first.")


def get_test_data(experiment: str = "A") -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    df_test = pd.read_csv(cfg.LABELED_TEST_PATH, parse_dates=["date"], low_memory=False)
    class_col = f"drought_class_{experiment}"
    valid = df_test[cfg.FEATURE_COLS + [class_col, "lon", "lat", "date"]].dropna(subset=cfg.FEATURE_COLS + [class_col])
    X = valid[cfg.FEATURE_COLS].values.astype("float32")
    y = valid[class_col].values.astype("int32")
    return X, y, valid


def compute_shap_values(model, X: np.ndarray, model_name: str) -> shap.Explanation:
    """Compute SHAP values using TreeExplainer."""
    print(f"[Phase 6] Computing SHAP values for {X.shape[0]:,} samples …")
    if "Random Forest" in model_name or "XGBoost" in model_name or "LightGBM" in model_name:
        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    else:
        explainer = shap.Explainer(model)

    # Subsample for speed if dataset large
    max_samples = 5000
    if X.shape[0] > max_samples:
        idx = np.random.RandomState(cfg.RANDOM_SEED).choice(X.shape[0], max_samples, replace=False)
        X_shap = X[idx]
        print(f"  Subsampled to {max_samples} rows for SHAP computation")
    else:
        X_shap = X

    shap_vals = explainer(X_shap)
    return shap_vals, X_shap


def plot_1_global_summary(shap_vals, X_shap: np.ndarray) -> None:
    """Classic beeswarm summary plot for multi-class SHAP."""
    os.makedirs(cfg.SHAP_DIR, exist_ok=True)

    # For multi-output, shap_vals.values has shape (n, n_features, n_classes)
    # We use the mean absolute across classes → global importance
    if shap_vals.values.ndim == 3:
        mean_abs = np.abs(shap_vals.values).mean(axis=2)
    else:
        mean_abs = np.abs(shap_vals.values)

    # Mean |SHAP| per feature
    imp = mean_abs.mean(axis=0)
    order = np.argsort(imp)[::-1]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]
    bars = ax.barh(
        np.array(FEATURE_DISPLAY)[order][::-1],
        imp[order][::-1],
        color=[colors[i % len(colors)] for i in range(len(order))],
        edgecolor="white",
        linewidth=0.8,
    )
    for bar, v in zip(bars, imp[order][::-1]):
        ax.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height() / 2,
                f"{v:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Mean |SHAP Value| (impact on drought class)", fontsize=11)
    ax.set_title("Global Feature Importance — SHAP Analysis\n"
                 "Mean absolute SHAP value across all classes", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, max(imp) * 1.25)

    out = os.path.join(cfg.SHAP_DIR, "shap_global_importance.png")
    fig.savefig(out, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


def plot_2_classwise_shap(shap_vals, y: np.ndarray, X_shap: np.ndarray) -> None:
    """Class-wise mean |SHAP| for each drought risk class."""
    os.makedirs(cfg.SHAP_DIR, exist_ok=True)

    if shap_vals.values.ndim != 3:
        print("  [SKIP] Class-wise SHAP requires multi-output (n, features, classes) shape.")
        return

    n_classes = shap_vals.values.shape[2]
    n_feats   = shap_vals.values.shape[1]
    fig, axes = plt.subplots(1, n_classes, figsize=(18, 5), sharey=True, constrained_layout=True)

    class_colors = [cfg.DROUGHT_CLASS_COLORS[c] for c in range(n_classes)]
    for cls_idx in range(n_classes):
        ax = axes[cls_idx]
        cls_shap = np.abs(shap_vals.values[:, :, cls_idx]).mean(axis=0)
        order    = np.argsort(cls_shap)[::-1]

        ax.barh(
            np.array(FEATURE_DISPLAY)[order][::-1],
            cls_shap[order][::-1],
            color=class_colors[cls_idx],
            edgecolor="white",
        )
        ax.set_title(f"Class {cls_idx}\n{cfg.DROUGHT_CLASS_LABELS[cls_idx]}", fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        if cls_idx == 0:
            ax.set_xlabel("Mean |SHAP|")

    fig.suptitle("Class-wise SHAP Feature Contributions", fontsize=13, fontweight="bold")
    out = os.path.join(cfg.SHAP_DIR, "shap_classwise.png")
    fig.savefig(out, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


def plot_3_dependence(shap_vals, X_shap: np.ndarray) -> None:
    """SHAP dependence plots: NDVI and LST with interaction colouring."""
    os.makedirs(cfg.SHAP_DIR, exist_ok=True)

    if shap_vals.values.ndim == 3:
        # Use the Extreme Risk class (class 4) for most informative view
        shap_matrix = shap_vals.values[:, :, 4]  # class 4 = Extreme Risk
        class_label = "Extreme Risk (Class 4)"
    else:
        shap_matrix = shap_vals.values
        class_label = "Model Output"

    feat_indices = {name: i for i, name in enumerate(cfg.FEATURE_COLS)}
    ndvi_idx  = feat_indices["ndvi"]
    lst_idx   = feat_indices["lst_day_celsius"]
    prec_idx  = feat_indices["precip_mm"]
    soil_idx  = feat_indices["soil_moisture"]

    pairs = [
        (ndvi_idx,  lst_idx,  "NDVI",              "LST (°C)",            "NDVI SHAP → colored by LST"),
        (prec_idx,  soil_idx, "Precipitation (mm)", "Soil Moisture",       "Precip SHAP → colored by Soil Moisture"),
        (lst_idx,   ndvi_idx, "LST (°C)",           "NDVI",                "LST SHAP → colored by NDVI"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    for ax, (feat_idx, color_feat_idx, xlabel, color_label, title) in zip(axes, pairs):
        scatter = ax.scatter(
            X_shap[:, feat_idx],
            shap_matrix[:, feat_idx],
            c=X_shap[:, color_feat_idx],
            cmap="RdYlGn",
            alpha=0.4,
            s=6,
            rasterized=True,
        )
        plt.colorbar(scatter, ax=ax, label=color_label, pad=0.01)
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("SHAP value", fontsize=10)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"SHAP Dependence Plots — {class_label}",
                 fontsize=12, fontweight="bold")
    out = os.path.join(cfg.SHAP_DIR, "shap_dependence.png")
    fig.savefig(out, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


def plot_4_waterfall_examples(shap_vals, X_shap: np.ndarray, y: np.ndarray) -> None:
    """Waterfall plots for representative pixels of 3 risk classes."""
    os.makedirs(cfg.SHAP_DIR, exist_ok=True)

    target_classes = [0, 2, 4]   # No Risk, Medium Risk, Extreme Risk
    found_indices  = {}

    for cls in target_classes:
        idx_arr = np.where(y[:len(X_shap)] == cls)[0]
        if len(idx_arr) > 0:
            found_indices[cls] = idx_arr[0]

    if len(found_indices) == 0:
        print("  [SKIP] Could not find example pixels for waterfall plots.")
        return

    if shap_vals.values.ndim == 3:
        # Dominant class = argmax for each sample → pick output for that class
        # For waterfall: use the Explanation object for the dominant class col
        pass

    fig, axes = plt.subplots(1, len(found_indices), figsize=(6 * len(found_indices), 6),
                             constrained_layout=True)
    if len(found_indices) == 1:
        axes = [axes]

    for ax, (cls, sample_idx) in zip(axes, found_indices.items()):
        label  = cfg.DROUGHT_CLASS_LABELS[cls]
        color  = cfg.DROUGHT_CLASS_COLORS[cls]

        if shap_vals.values.ndim == 3:
            sv = shap_vals.values[sample_idx, :, cls]
            bv = float(shap_vals.base_values[sample_idx, cls])
        else:
            sv = shap_vals.values[sample_idx, :]
            bv = float(shap_vals.base_values[sample_idx])

        raw_vals  = X_shap[sample_idx]
        feat_labels = [f"{n}\n({v:.3f})" for n, v in zip(FEATURE_DISPLAY, raw_vals)]

        order = np.argsort(np.abs(sv))[::-1]
        sv_ord = sv[order]
        lb_ord = np.array(feat_labels)[order]

        bar_colors = [color if v > 0 else "#95a5a6" for v in sv_ord]
        ax.barh(lb_ord[::-1], sv_ord[::-1], color=bar_colors[::-1],
                edgecolor="white", linewidth=0.8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"Class {cls}: {label}\n(base = {bv:.3f})", fontsize=10, fontweight="bold",
                     color=color)
        ax.set_xlabel("SHAP value contribution", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("SHAP Waterfall — Representative Pixels per Drought Class",
                 fontsize=12, fontweight="bold")
    out = os.path.join(cfg.SHAP_DIR, "shap_waterfall_examples.png")
    fig.savefig(out, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


def save_shap_values(shap_vals, X_shap: np.ndarray, y: np.ndarray) -> None:
    out = os.path.join(cfg.OUTPUT_DIR, "shap_values.pkl")
    with open(out, "wb") as f:
        pickle.dump({"shap_values": shap_vals.values,
                     "base_values": shap_vals.base_values,
                     "X_shap": X_shap,
                     "y": y,
                     "feature_names": cfg.FEATURE_COLS}, f)
    print(f"  SHAP values serialized → {out}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Determine best experiment (try A first, then B)
    best_exp = "A"

    model, model_name = load_best_model(experiment=best_exp)
    X_test, y_test, df_meta = get_test_data(experiment=best_exp)

    print(f"[Phase 6] Test samples: {len(X_test):,}  |  Classes: {np.unique(y_test)}")

    shap_vals, X_shap = compute_shap_values(model, X_test, model_name)

    # Align y to subsampled X
    y_shap = y_test[:len(X_shap)]

    print("\n[Phase 6] Generating plots …")
    plot_1_global_summary(shap_vals, X_shap)
    plot_2_classwise_shap(shap_vals, y_shap, X_shap)
    plot_3_dependence(shap_vals, X_shap)
    plot_4_waterfall_examples(shap_vals, X_shap, y_shap)

    save_shap_values(shap_vals, X_shap, y_shap)

    print("\n" + "="*60)
    print("  PHASE 6 — SHAP ANALYSIS COMPLETE ✓")
    print("="*60)
    print("  Physical interpretation guide:")
    print("  • NDVI: negative SHAP → vegetation stress → drought risk ↑")
    print("  • LST:  positive SHAP → surface heat → drought risk ↑")
    print("  • Prec: negative SHAP → low rainfall → drought risk ↑")
    print("  • Soil: negative SHAP → dry soil → drought risk ↑")
    print("="*60 + "\n")
