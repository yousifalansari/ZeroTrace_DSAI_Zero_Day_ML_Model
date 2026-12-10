"""Rebuild every final-report result, table and figure with one command.

    python reproduce_all.py              # final-report analyses + tables/figures (about 1-2 hours on 2 CPU cores)
    python reproduce_all.py --with-pr02  # also re-run the Progress Report 2 runner first (seeds 7 and 21)

Requires data/train.csv and data/test.csv (see README) and the packages in requirements-lock.txt.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

STAGES = ["seeds", "probs42", "threshold", "ablation", "neardup", "seeds_fixed",
          "errors", "iforest", "stats", "features"]


def run(cmd):
    print(f"\n=== {' '.join(cmd)}", flush=True)
    t = time.time()
    subprocess.run(cmd, check=True)
    print(f"=== done in {time.time() - t:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-pr02", action="store_true", help="re-run run_pr02.py (needed only if results/pr02 is missing)")
    a = ap.parse_args()
    py = sys.executable
    if a.with_pr02 or not os.path.exists("results/pr02/seed_sensitivity.csv"):
        run([py, "run_pr02.py", "--data-dir", "data", "--include-xgboost", "--repeat-seeds"])
    for f in glob.glob("results/final/seeds_fixed_*.csv"):
        os.remove(f)                       # avoid double-counting seeds from an earlier run
    for st in STAGES:
        run([py, "run_final.py", "--stage", st])
    run([py, "time_models.py"])
    run([py, "summarize_final.py"])
    print("\nAll results are in results/final/ (report_data.json holds every number in the report) "
          "and the figures in figures/final/.")


if __name__ == "__main__":
    main()
