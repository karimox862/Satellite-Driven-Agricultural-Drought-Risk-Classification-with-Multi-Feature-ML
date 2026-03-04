"""
run_pipeline.py
================
Master Pipeline Runner — Agricultural Drought Risk Classification System

Executes all 7 phases in sequence:
  Phase 1: Data Range Identification
  Phase 2: Range Classification → Stress Scores
  Phase 3: Multi-Index Drought Score (Exp A & B)
  Phase 4: Drought Class Generation
  Phase 5: ML Modeling (all 4 models, Exp A/B/C two-pass)
  Phase 6: SHAP Explainability
  Phase 7: Advanced Visualization & Validation

Usage:
  python run_pipeline.py
  python run_pipeline.py --skip-shap      # skip SHAP (saves time)
  python run_pipeline.py --phases 1 2 3   # run only selected phases
"""

import argparse
import subprocess
import sys
import os
import time

PHASES = {
    1: "01_data_range_identification.py",
    2: "02_range_classification.py",
    3: "03_drought_score.py",
    4: "04_drought_class.py",
    5: "05_ml_modeling.py",
    6: "06_shap_analysis.py",
    7: "07_visualization.py",
}

PHASE_NAMES = {
    1: "Data Range Identification",
    2: "Range Classification → Stress Scores",
    3: "Multi-Index Drought Score",
    4: "Drought Class Generation",
    5: "ML Modeling (4 models × 3 experiments)",
    6: "SHAP Explainability",
    7: "Advanced Visualization & Validation",
}


def run_phase(phase_num: int, script: str) -> bool:
    """Run a single phase script. Returns True on success."""
    print("\n" + "=" * 70)
    print(f"  PHASE {phase_num}: {PHASE_NAMES[phase_num]}")
    print("=" * 70)

    t0  = time.time()
    res = subprocess.run(
        [sys.executable, script],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=False,
    )
    elapsed = time.time() - t0

    if res.returncode == 0:
        print(f"\n  ✓ Phase {phase_num} completed in {elapsed:.1f}s")
        return True
    else:
        print(f"\n  ✗ Phase {phase_num} FAILED (exit code {res.returncode}) after {elapsed:.1f}s")
        return False


def main():
    parser = argparse.ArgumentParser(description="Agricultural Drought Risk Pipeline")
    parser.add_argument("--phases", nargs="*", type=int,
                        help="Phases to run (default: all)", default=None)
    parser.add_argument("--skip-shap", action="store_true",
                        help="Skip Phase 6 (SHAP — slow for large datasets)")
    args = parser.parse_args()

    selected = args.phases if args.phases else list(PHASES.keys())
    if args.skip_shap and 6 in selected:
        selected.remove(6)
        print("[Runner] Skipping Phase 6 (SHAP) as requested.")

    print("\n" + "█" * 70)
    print("  AGRICULTURAL DROUGHT RISK CLASSIFICATION SYSTEM")
    print("  Multi-Index MCDA + Machine Learning Pipeline")
    print("█" * 70)
    print(f"  Phases to run : {selected}")
    print(f"  Python        : {sys.executable}")
    print(f"  Working dir   : {os.path.dirname(os.path.abspath(__file__))}\n")

    total_start = time.time()
    failed      = []

    for phase_num in selected:
        script = PHASES.get(phase_num)
        if script is None:
            print(f"[Runner] Unknown phase {phase_num} — skipping.")
            continue

        success = run_phase(phase_num, script)
        if not success:
            failed.append(phase_num)
            print(f"[Runner] Stopping pipeline due to Phase {phase_num} failure.")
            break

    total_time = time.time() - total_start
    print("\n" + "█" * 70)
    if not failed:
        print(f"  ✓ PIPELINE COMPLETE — all phases OK  ({total_time:.1f}s total)")
        print()
        print("  Output files:")
        print("    outputs/range_stats.csv           ← Phase 1 range definitions")
        print("    outputs/scored_train/test.csv     ← Phase 2 stress scores")
        print("    outputs/labeled_train/test.csv    ← Phase 4 drought classes")
        print("    outputs/model_metrics.csv         ← Phase 5 performance table")
        print("    outputs/shap_values.pkl           ← Phase 6 SHAP values")
        print("    outputs/figures/                  ← All visualizations")
    else:
        print(f"  ✗ PIPELINE FAILED at phase(s): {failed}")
    print("█" * 70 + "\n")


if __name__ == "__main__":
    main()
