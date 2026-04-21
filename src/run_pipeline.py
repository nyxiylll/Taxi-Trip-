"""
===========================================================
  RUN THE ENTIRE PIPELINE IN ONE GO
  Taxi Trip Distance Prediction Challenge
===========================================================

Usage:
    python run_pipeline.py
"""

import subprocess
import sys
import os

scripts = [
    '1_data_preprocessing.py',
    '2_eda.py',
    '3_model_training.py',
    '4_generate_submission.py',
]

src_dir = os.path.dirname(os.path.abspath(__file__))

print("\n" + "=" * 55)
print("  TAXI TRIP DISTANCE PREDICTION -- FULL PIPELINE")
print("=" * 55 + "\n")

for i, script in enumerate(scripts, 1):
    print(f"\n" + "-"*55)
    print(f"  Running Step {i}/{len(scripts)}: {script}")
    print("-"*55)
    result = subprocess.run(
        [sys.executable, os.path.join(src_dir, script)],
        cwd=os.path.join(src_dir, '..'),
    )
    if result.returncode != 0:
        print(f"\n[ERROR] Error in {script}. Pipeline stopped.")
        sys.exit(1)

print("\n" + "=" * 55)
print("  PIPELINE COMPLETE!")
print("  Check the outputs/ folder for all results")
print("=" * 55 + "\n")
