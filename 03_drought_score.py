"""
03_drought_score.py
====================
Phase 3: Multi-Index Drought Score (MCDA-style weighted aggregation)

Weighted drought score per pixel-date:
  Drought_Score = w1*ndvi_score + w2*lst_score + w3*precip_score + w4*soil_score

Note: soil_score maxes contribute to higher scores (no drought).
      All feature scores are "stress scores" (0=extreme stress, 4=no stress),
      so a HIGHER weighted sum = LESS drought.

Normalization (min-max, using TRAINING min/max only):
  Drought_Score_norm = (S - S_min_train) / (S_max_train - S_min_train) ∈ [0, 1]

Three experiments:
  A: Equal weights (0.25 each)
  B: NDVI-weighted (NDVI=0.40, LST=0.25, Precip=0.20, Soil=0.15)
  C: RF importance-based (injected externally from 05_ml_modeling.py)

Anti-leakage: normalization min/max is computed on TRAINING data only,
              then applied identically to test data (2019).

Inputs:  outputs/scored_train.csv, outputs/scored_test.csv
Outputs: scored_train.csv, scored_test.csv (with drought_score_* columns added)
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg


# ─────────────────────────────────────────────────────────────────────────────
def compute_weighted_score(
    df: pd.DataFrame,
    weights: dict,
    experiment: str,
) -> pd.Series:
    """
    Compute raw weighted drought score for experiment A, B, or C.

    weights : dict mapping score_col → weight
    Returns : pd.Series of raw (un-normalized) scores
    """
    score = pd.Series(np.zeros(len(df)), index=df.index, dtype="float64")
    for col, w in weights.items():
        if col not in df.columns:
            print(f"  [WARNING] Score column '{col}' not found — setting contribution to 0.")
            continue
        score += w * df[col].astype("float64")
    return score


def normalize_score(
    train_raw: pd.Series,
    test_raw: Optional[pd.Series],
    experiment: str,
) -> tuple[pd.Series, pd.Series, float, float]:
    """
    Min-max normalize using training data stats only.
    Returns: (train_norm, test_norm, s_min, s_max)
    """
    s_min = float(train_raw.min())
    s_max = float(train_raw.max())

    if s_max - s_min < 1e-12:
        raise ValueError(f"[Exp {experiment}] Score range is zero: min=max={s_min}")

    train_norm = (train_raw - s_min) / (s_max - s_min)
    train_norm = train_norm.clip(0.0, 1.0)

    if test_raw is not None:
        test_norm = (test_raw - s_min) / (s_max - s_min)
        test_norm = test_norm.clip(0.0, 1.0)
    else:
        test_norm = None

    return train_norm, test_norm, s_min, s_max


def run_experiment(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    weights: dict,
    experiment: str,
) -> dict:
    """
    Full experiment pipeline: compute raw → normalize → return stats.
    Adds columns `drought_score_raw_{exp}` and `drought_score_norm_{exp}`
    to both DataFrames in-place.
    Returns dict with normalization stats for reporting.
    """
    raw_col  = f"drought_score_raw_{experiment}"
    norm_col = f"drought_score_norm_{experiment}"

    # Raw weighted score
    df_train[raw_col] = compute_weighted_score(df_train, weights, experiment)
    df_test[raw_col]  = compute_weighted_score(df_test,  weights, experiment)

    # Normalize (training statistics only)
    train_norm, test_norm, s_min, s_max = normalize_score(
        df_train[raw_col], df_test[raw_col], experiment
    )
    df_train[norm_col] = train_norm
    df_test[norm_col]  = test_norm

    # Validation
    assert df_train[norm_col].between(0, 1).all(), \
        f"[Exp {experiment}] Train normalized score outside [0,1]"
    assert df_test[norm_col].between(0, 1).all(), \
        f"[Exp {experiment}] Test normalized score outside [0,1]"

    print(f"  Experiment {experiment}: "
          f"train_raw=[{df_train[raw_col].min():.3f}, {df_train[raw_col].max():.3f}]  "
          f"norm_min={s_min:.4f}  norm_max={s_max:.4f}  "
          f"test_norm=[{test_norm.min():.3f}, {test_norm.max():.3f}]")

    return {"experiment": experiment, "s_min": s_min, "s_max": s_max}


# ─────────────────────────────────────────────────────────────────────────────
def add_experiment_c(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    weights_c: dict,
) -> None:
    """
    Add Experiment C columns using RF-derived weights.
    Called externally from 05_ml_modeling.py after RF training.
    Also updates config.WEIGHT_EXPERIMENTS['C'].
    """
    print("\n[Phase 3-C] Computing Experiment C (RF importance weights) …")
    for col, w in weights_c.items():
        print(f"  {col} : {w:.4f}")
    run_experiment(df_train, df_test, weights_c, "C")


def load_scored_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df_train = pd.read_csv(cfg.SCORED_TRAIN_PATH, parse_dates=["date"], low_memory=False)
    df_test  = pd.read_csv(cfg.SCORED_TEST_PATH,  parse_dates=["date"], low_memory=False)
    print(f"[Phase 3] Loaded scored_train: {len(df_train):,} rows")
    print(f"[Phase 3] Loaded scored_test : {len(df_test):,} rows")
    return df_train, df_test


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df_train, df_test = load_scored_data()

    print("\n[Phase 3] Running weighting experiments …")
    stats_list = []

    for exp_id, exp_cfg in cfg.WEIGHT_EXPERIMENTS.items():
        if exp_cfg is None:
            print(f"  Experiment {exp_id}: skipped (weights not yet available — will run after RF)")
            continue
        stats_list.append(
            run_experiment(df_train, df_test, exp_cfg, exp_id)
        )

    # Save updated DataFrames
    df_train.to_csv(cfg.SCORED_TRAIN_PATH, index=False, float_format="%.6f")
    df_test.to_csv(cfg.SCORED_TEST_PATH,  index=False, float_format="%.6f")
    print(f"\n[Phase 3] Saved updated scored_train.csv and scored_test.csv")

    # Summary table
    print("\n" + "=" * 60)
    print("  PHASE 3 — DROUGHT SCORE SUMMARY")
    print("=" * 60)
    print(f"  {'Exp':5s}  {'s_min':>10s}  {'s_max':>10s}")
    for s in stats_list:
        print(f"  {s['experiment']:5s}  {s['s_min']:10.4f}  {s['s_max']:10.4f}")
    print("=" * 60 + "\n")

    print("[Phase 3] COMPLETE ✓\n")
