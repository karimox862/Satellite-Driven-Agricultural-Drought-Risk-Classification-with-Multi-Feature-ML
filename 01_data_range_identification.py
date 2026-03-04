"""
01_data_range_identification.py
================================
Phase 1: Data Range Identification (Strict MCDA Method)

For each feature (NDVI, LST, Precipitation, Soil Moisture):
  - Group by calendar month (across all months in training period 2015-2018)
  - Compute per-month: minimum, maximum, mean
  - Compute:
      Global_Min_f = min of all monthly minimums
      Global_Max_f = max of all monthly maximums
      General_Range_f = [Global_Min_f, Global_Max_f]
      Interval_Width_f = General_Range_f / 5

Output:  outputs/range_stats.csv
"""

import os
import sys
import numpy as np
import pandas as pd

# ── project root on path ─────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

# ─────────────────────────────────────────────────────────────────────────────
def load_and_clean(path: str) -> pd.DataFrame:
    """Load CSV, parse dates, replace NODATA, return clean DataFrame."""
    print(f"[Phase 1] Loading data from: {path}")
    df = pd.read_csv(path, parse_dates=["date"], low_memory=False)

    # Replace NODATA sentinel with NaN for all feature columns
    for col in cfg.FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].replace(cfg.NODATA_VALUE, np.nan)

    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    print(f"  Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


def identify_ranges(df_train: pd.DataFrame) -> pd.DataFrame:
    """
    For each feature compute per-month stats, then aggregate to
    global min/max across all months in the training period.
    Returns a DataFrame with one row per feature.
    """
    records = []
    for feat in cfg.FEATURE_COLS:
        if feat not in df_train.columns:
            print(f"  [WARNING] Column '{feat}' not found in dataset — skipping.")
            continue

        series = df_train[["year", "month", feat]].dropna(subset=[feat])

        # Per-month statistics
        monthly = (
            series
            .groupby(["year", "month"])[feat]
            .agg(monthly_min="min", monthly_max="max", monthly_mean="mean")
            .reset_index()
        )

        # Global statistics across months
        g_min     = float(monthly["monthly_min"].min())
        g_max     = float(monthly["monthly_max"].max())
        g_mean    = float(monthly["monthly_mean"].mean())
        g_range   = g_max - g_min
        interval  = g_range / cfg.N_CLASSES

        records.append({
            "feature"       : feat,
            "global_min"    : g_min,
            "global_max"    : g_max,
            "global_mean"   : g_mean,
            "general_range" : g_range,
            "interval_width": interval,
            **{f"boundary_{k}": g_min + k * interval for k in range(cfg.N_CLASSES + 1)},
            "n_months"      : len(monthly),
            "n_non_null"    : int(series[feat].count()),
        })

        print(f"  {feat:20s}: [{g_min:.4f}, {g_max:.4f}]  "
              f"range={g_range:.4f}  step={interval:.4f}")

        # Detailed monthly table (diagnostic only)
        print(f"    Monthly stats (year, month, min, max, mean):")
        for _, row in monthly.iterrows():
            print(f"      {int(row.year)}-{int(row.month):02d}  "
                  f"min={row.monthly_min:.4f}  max={row.monthly_max:.4f}  "
                  f"mean={row.monthly_mean:.4f}")
        print()

    return pd.DataFrame(records)


def save_range_stats(stats_df: pd.DataFrame) -> None:
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    stats_df.to_csv(cfg.RANGE_STATS_PATH, index=False, float_format="%.6f")
    print(f"[Phase 1] Range stats saved to: {cfg.RANGE_STATS_PATH}")


def print_summary(stats_df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("  PHASE 1 — DATA RANGE IDENTIFICATION SUMMARY")
    print("=" * 70)
    print(f"  Training period : {cfg.TRAIN_YEARS[0]}–{cfg.TRAIN_YEARS[-1]}")
    print(f"  N stress classes: {cfg.N_CLASSES}")
    print()
    cols = ["feature", "global_min", "global_max", "general_range", "interval_width"]
    print(stats_df[cols].to_string(index=False, float_format="{:.4f}".format))
    print("=" * 70)
    print()

    print("  5-INTERVAL BOUNDARIES PER FEATURE")
    print("-" * 70)
    for _, row in stats_df.iterrows():
        bounds = [row[f"boundary_{k}"] for k in range(cfg.N_CLASSES + 1)]
        bounds_str = "  |  ".join(f"{b:.4f}" for b in bounds)
        direction  = "inverted (low=stress)" if not cfg.STRESS_DIRECTION[row["feature"]] else "direct (high=stress)"
        print(f"  {row['feature']:20s}  [{bounds_str}]")
        print(f"  {'':20s}  Stress direction: {direction}")
    print("=" * 70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load all data
    df = load_and_clean(cfg.DATA_PATH)

    # 2. Filter to training period
    df_train = df[df["year"].isin(cfg.TRAIN_YEARS)].copy()
    print(f"\n[Phase 1] Training rows (2015–2018): {len(df_train):,}")
    print(f"[Phase 1] Test rows    (2019)       : {len(df[df['year'].isin(cfg.TEST_YEARS)]):,}\n")

    # 3. Identify global data ranges
    stats_df = identify_ranges(df_train)

    # 4. Validation assertions
    for _, row in stats_df.iterrows():
        assert row["global_min"] < row["global_max"], \
            f"ERROR: Global_Min >= Global_Max for feature {row['feature']}"
        assert row["interval_width"] > 0, \
            f"ERROR: Interval width <= 0 for feature {row['feature']}"
    print("[Phase 1] Validation passed: all ranges are valid.\n")

    # 5. Save and report
    save_range_stats(stats_df)
    print_summary(stats_df)
    print("[Phase 1] COMPLETE ✓\n")
