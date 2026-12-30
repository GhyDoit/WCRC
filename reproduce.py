"""Replay the manuscript experiments, optionally refitting the main and annual models."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Refit the main and annual models. Supplementary Section C.3 uses archived fits.",
    )
    parser.add_argument(
        "--workers", type=int, default=3, help="Maximum number of worker processes"
    )
    parser.add_argument(
        "--only", choices=["main", "annual", "timing", "c3"], help="Run one experiment"
    )
    args = parser.parse_args()
    if args.refit and args.only in ("c3", "timing"):
        parser.error("--refit applies only to the main and annual experiments")
    if args.workers < 1:
        parser.error("Use at least one worker")
    env = dict(os.environ, WCRC_WORKERS=str(args.workers), VECLIB_MAXIMUM_THREADS="1")
    env.pop("WCRC_FIT_YEAR", None)

    def run(script, *options):
        print(f"Running {script}", *options, flush=True)
        subprocess.run(
            [sys.executable, script, *options], cwd=ROOT, env=env, check=True
        )

    flags = ["--refitted"] if args.refit else []
    if args.only in (None, "main"):
        if args.refit:
            run("refit.py", str(args.workers))
        run("replay60.py", *flags)
        run("compute.py", *flags)
    if args.only in (None, "c3"):
        run("supplementary_c3.py")
    if args.only in (None, "annual"):
        if args.refit:
            run("fit_year.py", "--workers", str(args.workers))
        run("annual.py", *flags)
    if args.only in (None, "timing"):
        run("timing/report.py")


if __name__ == "__main__":
    main()
