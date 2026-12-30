"""Reconstruct the timing columns of Table 6 from the individual i9 runs."""

import csv
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
NAMES = {
    "dmd": "DMD",
    "xie": "BC+EP",
    "liu": "LWEC",
    "cosa": "COSA",
    "delta": "δ-Adapter",
    "WCRC": "WCRC",
}


def report():
    rows = []
    for name in ("i9_references.csv", "wcrc.csv"):
        with (HERE / name).open(encoding="utf-8-sig", newline="") as src:
            rows.extend(csv.DictReader(src))
    if len(rows) != 18:
        raise ValueError("Expected three rounds for six methods.")
    print(f"{'Method':12} {'ms/day':>10} {'NYIS MAE (MW)':>16}")
    for key, label in NAMES.items():
        runs = [r for r in rows if r["method"] == key]
        if sorted(int(r["round"]) for r in runs) != [1, 2, 3]:
            raise ValueError(f"Unexpected rounds for {key}")
        if any(int(r["days"]) != 334 for r in runs):
            raise ValueError(f"Unexpected number of days for {key}")
        ms = median(1000 * float(r["seconds"]) / int(r["days"]) for r in runs)
        mae = median(float(r["MAE"]) for r in runs)
        print(f"{label:12} {ms:10.2f} {mae:16.2f}")


if __name__ == "__main__":
    report()
