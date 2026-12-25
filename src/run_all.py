"""Runs everything: checks the input, builds the exploration sample, runs the estimates, tests and figure.

    python run_all.py openpowerlifting_2026-12-19.parquet --quick     (test first: a few minutes)
    python run_all.py openpowerlifting_2026-12-19.parquet

Outputs go to .\\output (.\\output_quick for the test). The same command continues a stopped run.
"""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

SHA256 = "16f485eabad570f9bac5f94687ed70d00ffdca48c7476467129250e6cb36634f"
HERE = Path(__file__).resolve().parent


def run(script, *args):
    print(f"\n== {script}", flush=True)
    code = subprocess.run([sys.executable, str(HERE / script), *map(str, args)]).returncode
    if code:
        raise SystemExit(f"{script} stopped (code {code}); see the message above.")


ap = argparse.ArgumentParser()
ap.add_argument("parquet", type=Path)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--without-tabicl", action="store_true", help="for a computer with no NVIDIA GPU")
ap.add_argument("--any-export", action="store_true", help="accept another export, or one converted from CSV")
a = ap.parse_args()
with open(a.parquet, "rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != SHA256 and not a.any_export:
        raise SystemExit("This is not the 19 December 2026 OpenPowerlifting file the study is built on.")
out = HERE / ("output_quick" if a.quick else "output")
out.mkdir(exist_ok=True)
data, reps, n = out / "explore.parquet", 1 if a.quick else 200, 1000 if a.quick else 4000
methods = ["standard", "boosting"] + ([] if a.without_tabicl else ["TabICL"])
if not data.exists():
    run("prepare.py", a.parquet, data)
run("explore.py", data, out / "exploration_table.csv")
run("late_returners.py", a.parquet, out / "range_table.csv")
run("compare_methods.py", data, out / "method_table.csv", "--methods", *methods, *(["--n", 1500] if a.quick else []))
run("simulate.py", data, out / "simulation_methods.csv", "--reps", reps, "--n", n, "--methods", *methods)
run("simulate_range.py", data, out / "simulation_range.csv", "--reps", reps, "--n", 3 * n)
run("summarise.py", out / "simulation_methods.csv", out / "simulation_range.csv")
run("figure.py", out / "range_table.csv", out / "simulation_range.csv", out / "unseen_lifters.png")
print(f"\nDone. Send back the CSV files and the figure in {out}, but not explore.parquet.")
