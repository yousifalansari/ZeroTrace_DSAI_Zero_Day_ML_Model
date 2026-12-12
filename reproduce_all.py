"""Rebuild every final-report result, table and figure with one command.

    python reproduce_all.py            # tests + all scripts/run_final.py stages + summary tables + figures
    python reproduce_all.py --quick    # small-sample smoke test of the whole chain (a few minutes)

Requires data/train.csv and data/test.csv (see README) and the packages in requirements-lock.txt.
The full run takes about an hour on a 10-core laptop; scripts/run_final.py resumes the main stage if interrupted.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)  # run from the repository root wherever it is called from


def run(cmd):
    print(f"\n=== {' '.join(cmd)}", flush=True)
    t = time.time()
    subprocess.run(cmd, check=True)
    print(f"=== done in {time.time() - t:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test on a small stratified sample (results/quick/)")
    a = ap.parse_args()
    py = sys.executable
    run([py, "-m", "pytest", "-q", "tests/test_pipeline.py"])  # the seven pipeline tests named in the report
    run([py, "scripts/run_final.py", "--stage", "all"] + (["--quick"] if a.quick else []))
    if not a.quick:
        run([py, "scripts/summarize_final.py"])
        run([py, "scripts/make_figures.py"])
        import shutil
        if shutil.which("tectonic") and shutil.which("pandoc"):
            run(["bash", "report/build_report.sh"])
        else:
            print("Tectonic/pandoc not found: skipping the report rebuild (see README).")
    print("\nDone. Tables: results/final/  Figures: figures/final/  Report: report/")


if __name__ == "__main__":
    main()
