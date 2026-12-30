"""Fit the seven-region LightGBM panel using the preceding year's observations."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, nargs="*", default=list(range(2023, 2027)))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check gradients and forward predictions",
    )
    args = parser.parse_args()
    for year in args.years:
        if year not in range(2023, 2027):
            parser.error("Year must be in 2023–2026")
        print(f"LightGBM, test year {year}", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("refit.py")),
                "check" if args.check else str(args.workers),
            ],
            env=dict(os.environ, WCRC_FIT_YEAR=str(year)),
            check=True,
        )


if __name__ == "__main__":
    main()
