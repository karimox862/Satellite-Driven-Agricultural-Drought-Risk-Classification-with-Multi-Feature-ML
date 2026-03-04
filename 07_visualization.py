"""
07_visualization.py
====================
Phase 7: Advanced Visualization & Validation

Produces all publication-quality figures:

  A. Monthly drought risk maps for 2019 (lon/lat scatter, colored by class)
  B. Feature stress score maps (for a selected month)
  C. Temporal drought progression chart (% pixels per class, 2015–2019)
  D. Inter-annual drought comparison (% Extreme/High Risk per year)
  E. Weight experiment comparison (metric bar charts)
  F. Performance summary heatmap (all models × all experiments)

All figures: 150 DPI PNG saved to outputs/figures/

Inputs:
  outputs/labeled_train.csv
  outputs/labeled_test.csv
  outputs/scored_train.csv
  outputs/scored_test.csv
  outputs/model_metrics.csv
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.colors import BoundaryNorm, ListedColormap

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

# ─── Helpers ─────────────────────────────────────────────────────────────────
DROUGHT_CMAP = ListedColormap([cfg.DROUGHT_CLASS_COLORS[i] for i in range(5)])
DROUGHT_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], 5)


def load_all_data():
    print("[Phase 7] Loading datasets …")
    train = pd.read_csv(cfg.LABELED_TRAIN_PATH, parse_dates=["date"], low_memory=False)
    test  = pd.read_csv(cfg.LABELED_TEST_PATH,  parse_dates=["date"], low_memory=False)
    scored_train = pd.read_csv(cfg.SCORED_TRAIN_PATH, parse_dates=["date"], low_memory=False)
    scored_test  = pd.read_csv(cfg.SCORED_TEST_PATH,  parse_dates=["date"], low_memory=False)
    metrics = pd.read_csv(cfg.MODEL_METRICS_PATH)
    full = pd.concat([
        train.merge(scored_train[[c for c in scored_train.columns if c not in train.columns or c in ["pixel_id", "date"]],
                    ], on=["pixel_id", "date"], how="left") if "pixel_id" in train.columns else train,
        test.merge(scored_test[[c for c in scored_test.columns if c not in test.columns or c in ["pixel_id", "date"]],
                   ], on=["pixel_id", "date"], how="left") if "pixel_id" in test.columns else test,
    ], ignore_index=True)
    print(f"  Combined dataset: {len(full):,} rows")
    return train, test, scored_train, scored_test, metrics, full


def add_time_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "year" not in df.columns:
        df["year"]  = df["date"].dt.year
    if "month" not in df.columns:
        df["month"] = df["date"].dt.month
    return df


# ─── A. Monthly Drought Risk Maps (2019) ─────────────────────────────────────
def plot_monthly_drought_maps(df_test: pd.DataFrame, experiment: str = "A"):
    os.makedirs(cfg.DROUGHT_MAPS_DIR, exist_ok=True)
    df  = add_time_cols(df_test)
    col = f"drought_class_{experiment}"
    if col not in df.columns:
        print(f"  [SKIP] Column '{col}' not available for drought maps.")
        return

    months = sorted(df["month"].unique())
    n_cols = 4
    n_rows = int(np.ceil(len(months) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4.5 * n_rows), constrained_layout=True)
    axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes.flatten()

    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]

    for i, month in enumerate(months):
        ax   = axes[i]
        sub  = df[df["month"] == month].dropna(subset=["lon", "lat", col])
        sc   = ax.scatter(
            sub["lon"], sub["lat"],
            c=sub[col].astype("float"),
            cmap=DROUGHT_CMAP, norm=DROUGHT_NORM,
            s=4, alpha=0.7, rasterized=True,
        )
        ax.set_title(f"{month_names[month-1]} 2019", fontsize=10, fontweight="bold")
        ax.set_xlabel("Longitude", fontsize=7)
        ax.set_ylabel("Latitude", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["top", "right"]].set_visible(False)

    # Turn off unused axes
    for j in range(len(months), len(axes)):
        axes[j].set_visible(False)

    # Shared legend
    legend_patches = [
        mpatches.Patch(color=cfg.DROUGHT_CLASS_COLORS[c],
                       label=f"Class {c}: {cfg.DROUGHT_CLASS_LABELS[c]}")
        for c in range(5)
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=5, fontsize=9, frameon=True,
               bbox_to_anchor=(0.5, -0.02))

    exp_label = cfg.WEIGHT_EXPERIMENTS[experiment]["label"] if cfg.WEIGHT_EXPERIMENTS.get(experiment) else experiment
    fig.suptitle(f"Monthly Agricultural Drought Risk Maps — 2019\n"
                 f"Experiment {experiment}: {exp_label}",
                 fontsize=13, fontweight="bold")

    out = os.path.join(cfg.DROUGHT_MAPS_DIR, f"monthly_drought_maps_2019_exp{experiment}.png")
    fig.savefig(out, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [A] Saved → {out}")


# ─── B. Stress Score Maps (one month) ────────────────────────────────────────
def plot_stress_score_maps(df_scored: pd.DataFrame, month: int = 7, year: int = 2019):
    os.makedirs(cfg.STRESS_MAPS_DIR, exist_ok=True)
    df  = add_time_cols(df_scored)
    sub = df[(df["year"] == year) & (df["month"] == month)].dropna(subset=["lon","lat"])

    if len(sub) == 0:
        print(f"  [SKIP] No data for {year}-{month:02d}")
        return

    score_cols   = [c for c in cfg.SCORE_COLS if c in sub.columns]
    n            = len(score_cols)
    score_labels = {
        "ndvi_score"   : "NDVI Stress Score",
        "lst_score"    : "LST Stress Score",
        "precip_score" : "Precipitation Stress Score",
        "soil_score"   : "Soil Moisture Stress Score",
    }

    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), constrained_layout=True)
    for ax, col in zip(axes, score_cols):
        sc = ax.scatter(
            sub["lon"], sub["lat"],
            c=sub[col].astype("float"),
            cmap="RdYlGn",
            vmin=0, vmax=4,
            s=5, alpha=0.8, rasterized=True,
        )
        plt.colorbar(sc, ax=ax, label="Stress Score (0=Extreme, 4=None)", pad=0.01)
        ax.set_title(score_labels.get(col, col), fontsize=10, fontweight="bold")
        ax.set_xlabel("Longitude", fontsize=8)
        ax.set_ylabel("Latitude", fontsize=8)
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Feature Stress Score Maps — {month_names[month-1]} {year}",
                 fontsize=12, fontweight="bold")
    out = os.path.join(cfg.STRESS_MAPS_DIR, f"stress_maps_{year}_{month:02d}.png")
    fig.savefig(out, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [B] Saved → {out}")


# ─── C. Temporal Drought Progression ─────────────────────────────────────────
def plot_temporal_progression(all_labeled: list[pd.DataFrame], experiment: str = "A"):
    class_col = f"drought_class_{experiment}"
    dfs = [df for df in all_labeled if class_col in df.columns]
    if not dfs:
        print(f"  [SKIP] No data with '{class_col}' for temporal progression.")
        return

    df   = pd.concat(dfs, ignore_index=True)
    df   = add_time_cols(df)
    df   = df.dropna(subset=[class_col])
    df["ym"] = df["date"].dt.to_period("M")

    monthly_pct = (
        df.groupby(["ym", class_col])
        .size()
        .reset_index(name="count")
    )
    monthly_pct["total"] = monthly_pct.groupby("ym")["count"].transform("sum")
    monthly_pct["pct"]   = 100.0 * monthly_pct["count"] / monthly_pct["total"]
    pivot = monthly_pct.pivot(index="ym", columns=class_col, values="pct").fillna(0)
    pivot.columns = [cfg.DROUGHT_CLASS_LABELS[c] for c in pivot.columns]
    pivot = pivot.sort_index()

    fig, ax = plt.subplots(figsize=(18, 6))
    colors_ordered = [cfg.DROUGHT_CLASS_COLORS[c] for c in range(5)]
    col_labels     = [cfg.DROUGHT_CLASS_LABELS[c] for c in range(5)]
    available_cols = [c for c in col_labels if c in pivot.columns]
    avail_colors   = [colors_ordered[col_labels.index(c)] for c in available_cols]

    pivot[available_cols].plot(
        ax=ax, kind="area", stacked=True,
        color=avail_colors, alpha=0.80,
        linewidth=0,
    )

    # Vertical line for train/test boundary
    train_end = df[df["year"].isin(cfg.TRAIN_YEARS)]["ym"].max()
    ax.axvline(len(pivot[pivot.index <= train_end]) - 0.5,
               color="black", linewidth=1.5, linestyle="--", alpha=0.7)
    ax.text(len(pivot[pivot.index <= train_end]) - 0.3, 98,
            "← Train | Test →", fontsize=9, va="top")

    ax.set_xlim(0, len(pivot) - 1)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Month", fontsize=11)
    ax.set_ylabel("% of pixels", fontsize=11)
    ax.set_title(f"Temporal Drought Risk Progression (2015–2019)\nExperiment {experiment}",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9, ncol=5)
    ax.spines[["top", "right"]].set_visible(False)

    # X-tick labels (year boundaries)
    year_ticks = []
    year_labels = []
    for yr in range(2015, 2020):
        idxs = [i for i, p in enumerate(pivot.index) if p.year == yr and p.month == 1]
        if idxs:
            year_ticks.append(idxs[0])
            year_labels.append(str(yr))
    ax.set_xticks(year_ticks)
    ax.set_xticklabels(year_labels, fontsize=10)

    out = os.path.join(cfg.VALIDATION_DIR, f"temporal_progression_exp{experiment}.png")
    os.makedirs(cfg.VALIDATION_DIR, exist_ok=True)
    fig.savefig(out, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [C] Saved → {out}")


# ─── D. Inter-annual Drought Comparison ──────────────────────────────────────
def plot_interannual_comparison(all_labeled: list[pd.DataFrame], experiment: str = "A"):
    class_col = f"drought_class_{experiment}"
    dfs = [df for df in all_labeled if class_col in df.columns]
    if not dfs:
        return

    df   = pd.concat(dfs, ignore_index=True)
    df   = add_time_cols(df)
    df   = df.dropna(subset=[class_col])

    year_pct = (
        df.groupby(["year", class_col])
        .size()
        .reset_index(name="count")
    )
    year_pct["total"] = year_pct.groupby("year")["count"].transform("sum")
    year_pct["pct"]   = 100.0 * year_pct["count"] / year_pct["total"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)

    # Stacked bar
    ax  = axes[0]
    years  = sorted(df["year"].unique())
    pivot2 = year_pct.pivot(index="year", columns=class_col, values="pct").fillna(0)
    pivot2.columns = [int(c) for c in pivot2.columns]
    bottom = np.zeros(len(years))

    for cls in range(5):
        if cls in pivot2.columns:
            vals = pivot2[cls].values
            ax.bar(years, vals, bottom=bottom,
                   color=cfg.DROUGHT_CLASS_COLORS[cls],
                   label=f"Class {cls}: {cfg.DROUGHT_CLASS_LABELS[cls]}",
                   edgecolor="white", linewidth=0.5)
            bottom += vals

    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel("% of pixel-months", fontsize=11)
    ax.set_title("Annual Drought Class Distribution", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(years)

    # Line chart: Extreme + High Risk trend
    ax2 = axes[1]
    for cls, ls in [(4, "-"), (3, "--")]:
        if cls in pivot2.columns:
            ax2.plot(years, pivot2[cls].values, marker="o", linewidth=2,
                     linestyle=ls, color=cfg.DROUGHT_CLASS_COLORS[cls],
                     label=f"Class {cls}: {cfg.DROUGHT_CLASS_LABELS[cls]}")

    ax2.set_xlabel("Year", fontsize=11)
    ax2.set_ylabel("% of pixels", fontsize=11)
    ax2.set_title("Extreme & High Drought Risk Trend (2015–2019)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_xticks(years)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Inter-annual Drought Risk Comparison", fontsize=13, fontweight="bold")
    out = os.path.join(cfg.VALIDATION_DIR, f"interannual_comparison_exp{experiment}.png")
    fig.savefig(out, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [D] Saved → {out}")


# ─── F. Performance Summary Heatmap ──────────────────────────────────────────
def plot_performance_heatmap(metrics: pd.DataFrame):
    os.makedirs(cfg.FIGURES_DIR, exist_ok=True)
    key_cols = ["accuracy", "macro_f1", "kappa", "roc_auc_ovr"]
    key_labels = ["Accuracy", "Macro F1", "Kappa", "ROC-AUC"]

    metrics["model_exp"] = metrics["model"] + " (Exp " + metrics["experiment"] + ")"
    pivot = metrics.set_index("model_exp")[key_cols]
    pivot.columns = key_labels

    fig, ax = plt.subplots(figsize=(10, len(pivot) * 0.55 + 2), constrained_layout=True)
    sns.heatmap(
        pivot, annot=True, fmt=".3f", cmap="YlGn",
        vmin=0, vmax=1, linewidths=0.5,
        annot_kws={"size": 9},
        ax=ax,
    )
    ax.set_title("Model Performance Heatmap — All Experiments",
                 fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    out = os.path.join(cfg.FIGURES_DIR, "performance_heatmap.png")
    fig.savefig(out, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [F] Saved → {out}")


def plot_weight_experiment_bars(metrics: pd.DataFrame):
    """Bar chart comparing experiments A/B/C across models."""
    os.makedirs(cfg.FIGURES_DIR, exist_ok=True)
    exp_list    = sorted(metrics["experiment"].unique())
    model_list  = metrics["model"].unique()

    fig, ax = plt.subplots(figsize=(12, 5))
    x     = np.arange(len(model_list))
    width = 0.25
    colors = ["#3498db", "#e67e22", "#2ecc71"]

    for i, exp in enumerate(exp_list):
        sub  = metrics[metrics["experiment"] == exp]
        vals = [sub[sub["model"] == m]["macro_f1"].values[0]
                if len(sub[sub["model"] == m]) > 0 else 0
                for m in model_list]
        exp_label = cfg.WEIGHT_EXPERIMENTS[exp]["label"] if cfg.WEIGHT_EXPERIMENTS.get(exp) else f"Exp {exp}"
        bars = ax.bar(x + (i - 1) * width, vals, width * 0.9,
                      label=f"Exp {exp}: {exp_label}",
                      color=colors[i % len(colors)],
                      edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(model_list, rotation=15, ha="right")
    ax.set_ylabel("Macro F1-Score")
    ax.set_ylim(0, 1.1)
    ax.set_title("Macro F1 Comparison Across Weighting Experiments",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    out = os.path.join(cfg.FIGURES_DIR, "weight_experiment_comparison.png")
    fig.savefig(out, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [E] Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Load
    try:
        train  = pd.read_csv(cfg.LABELED_TRAIN_PATH, parse_dates=["date"], low_memory=False)
        test   = pd.read_csv(cfg.LABELED_TEST_PATH,  parse_dates=["date"], low_memory=False)
        scored_train = pd.read_csv(cfg.SCORED_TRAIN_PATH, parse_dates=["date"], low_memory=False)
        scored_test  = pd.read_csv(cfg.SCORED_TEST_PATH,  parse_dates=["date"], low_memory=False)
        metrics = pd.read_csv(cfg.MODEL_METRICS_PATH)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}\nRun phases 1–5 first.")
        sys.exit(1)

    print("[Phase 7] Generating publication-quality figures …\n")

    best_exp   = "A"
    all_labeled = [train, test]

    # A. Monthly drought maps (2019 test)
    plot_monthly_drought_maps(test, experiment=best_exp)

    # B. Stress score maps (July 2019 and January 2019)
    scored_all = pd.concat([scored_train, scored_test], ignore_index=True)
    for month in [7, 1]:
        plot_stress_score_maps(scored_all, month=month, year=2019)

    # C. Temporal progression (full 2015–2019)
    plot_temporal_progression(all_labeled, experiment=best_exp)

    # D. Inter-annual comparison
    plot_interannual_comparison(all_labeled, experiment=best_exp)

    # E/F. Performance charts
    if len(metrics) > 0:
        plot_weight_experiment_bars(metrics)
        plot_performance_heatmap(metrics)

    print("\n[Phase 7] COMPLETE ✓ — All figures saved to outputs/figures/\n")
