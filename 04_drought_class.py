"""
04_drought_class.py
====================
Phase 4: Final Drought Class Generation

Converts the normalized drought score [0, 1] into 5 drought risk classes
using equal-interval division derived from TRAINING data thresholds:

  Drought_Score_norm → class mapping:
    [0.0, 0.2)  → Class 4: Extreme Risk   (lowest score = all features at worst stress)
    [0.2, 0.4)  → Class 3: High Risk
    [0.4, 0.6)  → Class 2: Medium Risk
    [0.6, 0.8)  → Class 1: Low Risk
    [0.8, 1.0]  → Class 0: No Risk

Anti-leakage policy:
  - Training class thresholds are fixed at equal intervals of [0, 1].
  - These exact thresholds are applied unchanged to the 2019 test set.

Inputs:  outputs/scored_train.csv, outputs/scored_test.csv
Outputs: outputs/labeled_train.csv, outputs/labeled_test.csv
         (with drought_class_{A/B/C} columns)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg


# ─────────────────────────────────────────────────────────────────────────────
# Equal 5-interval thresholds on [0, 1]
CLASS_BOUNDARIES = np.linspace(0.0, 1.0, cfg.N_CLASSES + 1)  # [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

def score_to_class(norm_score: pd.Series) -> pd.Series:
    """
    Convert a normalized score [0,1] to a drought risk class (0–4).
    Low score → high drought risk (class 4).
    """
    # pd.cut with 5 equal bins over [0, 1]
    classes = pd.cut(
        norm_score,
        bins=CLASS_BOUNDARIES,
        labels=[2, 1, 0],   # bin0=[0,0.2) → class 4, … bin4=[0.8,1] → class 0
        include_lowest=True,
        right=False,
    )
    return classes.astype("Int8")


def classify_all_experiments(
    df: pd.DataFrame,
    experiments: list[str],
    tag: str,
) -> pd.DataFrame:
    """Apply class generation for experiments A, B (and C if available)."""
    out = df.copy()
    print(f"\n[Phase 4] Classifying drought risk for {tag} set …")

    for exp in experiments:
        norm_col  = f"drought_score_norm_{exp}"
        class_col = f"drought_class_{exp}"

        if norm_col not in df.columns:
            print(f"  Experiment {exp}: column '{norm_col}' not found — skipping.")
            continue

        out[class_col] = score_to_class(df[norm_col])

        # Validation
        unique_classes = sorted(out[class_col].dropna().unique())
        assert all(0 <= c <= 4 for c in unique_classes), \
            f"Class out of [0,4] for {tag} Exp {exp}: {unique_classes}"

        dist = out[class_col].value_counts().sort_index().to_dict()
        total = len(out)
        print(f"  Exp {exp}  Classes present: {unique_classes}")
        for cls_id, cnt in sorted(dist.items()):
            label   = cfg.DROUGHT_CLASS_LABELS[cls_id]
            pct     = 100.0 * cnt / total
            bar     = "█" * int(pct / 2)
            print(f"    Class {cls_id} ({label:12s}): {cnt:7,}  ({pct:5.1f}%)  {bar}")

    return out


def plot_class_distribution(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    experiments: list[str],
) -> None:
    """Bar charts of class distributions for each experiment."""
    os.makedirs(cfg.FIGURES_DIR, exist_ok=True)
    colors = [cfg.DROUGHT_CLASS_COLORS[i] for i in range(3)]

    fig, axes = plt.subplots(
        len(experiments), 2,
        figsize=(14, 4 * len(experiments)),
        constrained_layout=True,
    )
    if len(experiments) == 1:
        axes = [axes]

    for row_idx, exp in enumerate(experiments):
        class_col = f"drought_class_{exp}"
        exp_label = cfg.WEIGHT_EXPERIMENTS[exp]["label"] if cfg.WEIGHT_EXPERIMENTS.get(exp) else f"Experiment {exp}"

        for col_idx, (df, tag) in enumerate([(df_train, "Train (2015–2018)"),
                                              (df_test,  "Test (2019)")]):
            ax = axes[row_idx][col_idx]
            if class_col not in df.columns:
                ax.set_visible(False)
                continue

            counts = df[class_col].value_counts().sort_index()
            pcts   = 100.0 * counts / counts.sum()

            bars = ax.bar(
                [cfg.DROUGHT_CLASS_LABELS[i] for i in counts.index],
                pcts.values,
                color=[cfg.DROUGHT_CLASS_COLORS[i] for i in counts.index],
                edgecolor="white",
                linewidth=1.2,
            )
            for bar, pct in zip(bars, pcts.values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{pct:.1f}%",
                    ha="center", va="bottom", fontsize=9, fontweight="bold",
                )
            ax.set_title(f"Experiment {exp} — {exp_label}\n{tag}", fontsize=11)
            ax.set_ylabel("% of pixels")
            ax.set_ylim(0, max(pcts.values) * 1.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="x", rotation=25)

    fig.suptitle("Drought Risk Class Distribution", fontsize=14, fontweight="bold")
    out_path = os.path.join(cfg.FIGURES_DIR, "class_distribution.png")
    fig.savefig(out_path, dpi=cfg.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Phase 4] Class distribution plot saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[Phase 4] Loading scored data …")
    df_train = pd.read_csv(cfg.SCORED_TRAIN_PATH, parse_dates=["date"], low_memory=False)
    df_test  = pd.read_csv(cfg.SCORED_TEST_PATH,  parse_dates=["date"], low_memory=False)

    # Find which experiments have been scored
    experiments = [
        exp for exp in ["A", "B", "C"]
        if f"drought_score_norm_{exp}" in df_train.columns
    ]
    print(f"[Phase 4] Experiments to classify: {experiments}")

    # Show class boundaries
    print(f"\n[Phase 4] Drought class boundaries (equal-interval over [0,1]):")
    for k in range(cfg.N_CLASSES):
        lo  = CLASS_BOUNDARIES[k]
        hi  = CLASS_BOUNDARIES[k + 1]
        cls = cfg.N_CLASSES - 1 - k   # class 4→0
        label = cfg.DROUGHT_CLASS_LABELS[cls]
        print(f"  [{lo:.1f}, {hi:.1f})  →  Class {cls}: {label}")
    print()

    # Classify
    df_train = classify_all_experiments(df_train, experiments, "TRAIN")
    df_test  = classify_all_experiments(df_test,  experiments, "TEST")

    # Plot
    plot_class_distribution(df_train, df_test, experiments)

    # Save
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    df_train.to_csv(cfg.LABELED_TRAIN_PATH, index=False, float_format="%.6f")
    df_test.to_csv(cfg.LABELED_TEST_PATH,   index=False, float_format="%.6f")
    print(f"\n[Phase 4] Saved → {cfg.LABELED_TRAIN_PATH}")
    print(f"[Phase 4] Saved → {cfg.LABELED_TEST_PATH}")
    print("[Phase 4] COMPLETE ✓\n")
