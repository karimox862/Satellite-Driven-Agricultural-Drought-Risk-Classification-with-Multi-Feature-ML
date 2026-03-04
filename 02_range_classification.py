"""
02_range_classification.py
===========================
Phase 2: Range Classification → Stress Score Columns

For each feature, divide General_Range into 5 equal-width bins.
Assign stress scores (0–4) with direction:
  - NDVI    : inverted  (low value = high drought stress → score 0)
  - LST     : direct    (high value = high drought stress → score 0)
  - Precip  : inverted
  - Soil SM : inverted

Score semantics:
  0 = Extreme Stress
  1 = High Stress
  2 = Moderate Stress
  3 = Low Stress
  4 = No Stress

Key anti-leakage rule:
  Thresholds (boundaries) are derived ONLY from training data (Phase 1).
  The SAME thresholds are applied to test data (2019).

Inputs:  outputs/range_stats.csv  +  gee_merged_2015_2019.csv
Outputs: outputs/scored_train.csv, outputs/scored_test.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

# ─────────────────────────────────────────────────────────────────────────────
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load full dataset + range stats; split into train / test."""
    print("[Phase 2] Loading data …")
    df = pd.read_csv(cfg.DATA_PATH, parse_dates=["date"], low_memory=False)

    # Clean NODATA
    for col in cfg.FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].replace(cfg.NODATA_VALUE, np.nan)

    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month

    df_train = df[df["year"].isin(cfg.TRAIN_YEARS)].copy()
    df_test  = df[df["year"].isin(cfg.TEST_YEARS)].copy()
    stats_df = pd.read_csv(cfg.RANGE_STATS_PATH)

    print(f"  Train rows : {len(df_train):,}")
    print(f"  Test rows  : {len(df_test):,}")
    return df_train, df_test, stats_df


def get_boundaries(stats_df: pd.DataFrame, feature: str) -> list[float]:
    """Return the 6 boundary values for a given feature."""
    row = stats_df[stats_df["feature"] == feature].iloc[0]
    return [row[f"boundary_{k}"] for k in range(cfg.N_CLASSES + 1)]


def assign_stress_score(
    values: pd.Series,
    boundaries: list[float],
    inverted: bool,
    feature_name: str,
) -> pd.Series:
    """
    Bin raw values into 5 equal-width intervals and convert to stress score.

    Stress score (raw bin index k, 0=lowest interval, 4=highest interval):
      inverted  → stress_score = 4 - k   (low raw value = high stress)
      direct    → stress_score = k        (high raw value = high stress)

    Values outside [boundary_0, boundary_5] are clipped to the valid range.
    Missing values → cfg.MISSING_STRESS_SCORE (Moderate).
    """
    # Clip outliers to training range
    b_min, b_max = boundaries[0], boundaries[-1]
    clipped = values.clip(lower=b_min, upper=b_max)

    # Digitize: returns bin index 1..N (0 and N+1 are edge overflow)
    bin_edges = boundaries[1:-1]  # inner edges only
    raw_bin   = pd.Series(
        np.digitize(clipped.fillna(np.nan), bin_edges, right=False),
        index=values.index,
        dtype="float64",
    )

    # Convert to 0..4 stress score
    # inverted (low raw = high stress = low score):  score = bin
    #   bin 0 (lowest raw) → score 0 (Extreme Stress) ✓
    # direct  (high raw = high stress = low score):  score = 4 - bin
    #   bin 4 (highest raw) → score 0 (Extreme Stress) ✓
    if inverted:
        score = raw_bin                           # low value → low score (extreme stress)
    else:
        score = (cfg.N_CLASSES - 1) - raw_bin    # high value → low score (extreme stress)

    # Clamp to [0, 4]
    score = score.clip(0, cfg.N_CLASSES - 1)

    # Handle NaN: assign moderate stress
    missing_mask = values.isna()
    n_missing    = missing_mask.sum()
    score[missing_mask] = cfg.MISSING_STRESS_SCORE

    if n_missing > 0:
        pct = 100.0 * n_missing / len(values)
        print(f"    {feature_name}: {n_missing:,} NaN → score {cfg.MISSING_STRESS_SCORE} "
              f"(Moderate) [{pct:.1f}% of rows]")

    return score.astype("int8")


def classify_features(df: pd.DataFrame, stats_df: pd.DataFrame, tag: str) -> pd.DataFrame:
    """
    Apply range classification to all features.
    tag: 'TRAIN' or 'TEST' for log messages.
    """
    out = df.copy()
    print(f"\n[Phase 2] Classifying features for {tag} set …")

    for feat, score_col in cfg.FEATURE_SCORE_MAP.items():
        if feat not in df.columns:
            print(f"  [WARNING] Feature '{feat}' not found — skipping.")
            continue

        boundaries = get_boundaries(stats_df, feat)
        inverted   = not cfg.STRESS_DIRECTION[feat]

        out[score_col] = assign_stress_score(
            df[feat], boundaries, inverted, feat
        )

        # Validation
        unique_vals = sorted(out[score_col].unique())
        dist = out[score_col].value_counts().sort_index().to_dict()
        print(f"  {feat:20s} → {score_col:14s}"
              f"  values={unique_vals}"
              f"  dist={dist}")

        assert all(0 <= v <= 4 for v in unique_vals), \
            f"ERROR: Score out of [0,4] for {feat}: {unique_vals}"

    return out


def save_scored(df: pd.DataFrame, path: str) -> None:
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f")
    print(f"  Saved → {path}")


def print_stress_legend(stats_df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("  PHASE 2 — STRESS SCORE CLASSIFICATION TABLE")
    print("=" * 80)
    print(f"  {'Score':>6}  {'Meaning':20s}  Description")
    print(f"  {4:>6}  {'No Stress':20s}  Favorable conditions")
    print(f"  {3:>6}  {'Low Stress':20s}  Slightly below optimal")
    print(f"  {2:>6}  {'Moderate Stress':20s}  Noticeably stressed")
    print(f"  {1:>6}  {'High Stress':20s}  Severely stressed")
    print(f"  {0:>6}  {'Extreme Stress':20s}  Critical drought conditions")
    print("=" * 80)

    for _, row in stats_df.iterrows():
        feat    = row["feature"]
        inv     = not cfg.STRESS_DIRECTION[feat]
        bounds  = [row[f"boundary_{k}"] for k in range(cfg.N_CLASSES + 1)]
        print(f"\n  Feature: {feat} ({'inverted' if inv else 'direct'})")
        print(f"  {'Interval':30s}  Raw Bin  Stress Score  Meaning")
        for k in range(cfg.N_CLASSES):
            lo   = bounds[k]
            hi   = bounds[k + 1]
            # Corrected: inverted → score = bin (bin 0 = Extreme Stress)
            #            direct   → score = 4-bin (bin 4 = Extreme Stress)
            sc   = k if inv else (cfg.N_CLASSES - 1 - k)
            name = ["Extreme Stress", "High Stress", "Moderate Stress",
                    "Low Stress", "No Stress"][sc]
            print(f"  [{lo:10.4f}, {hi:10.4f})  bin={k}    score={sc}  {name}")
    print("=" * 80 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df_train, df_test, stats_df = load_data()

    # Classify both splits (thresholds from training data only)
    df_train_scored = classify_features(df_train, stats_df, "TRAIN")
    df_test_scored  = classify_features(df_test,  stats_df, "TEST")

    # Save
    save_scored(df_train_scored, cfg.SCORED_TRAIN_PATH)
    save_scored(df_test_scored,  cfg.SCORED_TEST_PATH)

    # Print legend and bins
    print_stress_legend(stats_df)

    print("[Phase 2] COMPLETE ✓\n")
