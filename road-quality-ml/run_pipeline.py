"""
Run Full Pipeline — Road Quality Prediction
============================================
Convenience script to run the entire pipeline in order.

Usage:
  python run_pipeline.py          # Run all steps
  python run_pipeline.py --step 1 # Run only step 1
"""

import os
import sys
import argparse
import subprocess

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")

STEPS = {
    1: ("01_collect_osm_data.py",   "📡 Collecting OSM data for European cities"),
    2: ("02_feature_engineering.py","🔧 Engineering features from OSM tags"),
    3: ("03_label_generation.py",   "🏷️  Generating road quality labels"),
    4: ("04_train_model.py",        "🤖 Training ML models (LightGBM/XGBoost/LR)"),
    5: ("05_evaluate_model.py",     "📊 Evaluating model & saving charts"),
    6: ("06_predict_and_map.py --city Berlin", "🗺️  Generating quality map for Berlin"),
}


def run_step(step_num: int):
    script_info = STEPS[step_num]
    script_name = script_info[0]
    description = script_info[1]

    print(f"\n{'='*60}")
    print(f"STEP {step_num}/6: {description}")
    print(f"{'='*60}")

    parts = script_name.split(" ")
    script_file = os.path.join(SCRIPTS_DIR, parts[0])
    args = parts[1:]

    cmd = [sys.executable, "-u", script_file] + args
    result = subprocess.run(cmd, cwd=BASE_DIR)

    if result.returncode != 0:
        print(f"\n❌ Step {step_num} failed! Check errors above.")
        sys.exit(1)
    else:
        print(f"\n✅ Step {step_num} completed successfully!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, choices=range(1, 7),
                        help="Run only this step number (1-6)")
    args = parser.parse_args()

    print("\n🌍 Road Quality Prediction — ML Pipeline")
    print("="*60)
    print("Models: LightGBM | XGBoost | Logistic Regression")
    print("Data  : European cities (Berlin, Amsterdam, Vienna)")
    print("\nPipeline Steps:")
    for num, (script, desc) in STEPS.items():
        print(f"  Step {num}: {desc}")
    print()

    if args.step:
        run_step(args.step)
    else:
        for step_num in range(1, 7):
            run_step(step_num)

    print("\n🎉 Pipeline complete!")
    print("   Open outputs/maps/ folder to view road quality maps.")


if __name__ == "__main__":
    main()
