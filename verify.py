"""Replay the paper's WCRC model from archived day-ahead forecasts."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import csv
from pathlib import Path

import numpy as np
from wcrc import WCRC


ROOT = Path(__file__).resolve().parent
REGIONS = ("NYIS", "ON", "BR_SE", "DE", "FR", "ES", "NL")


def scores(y, truth):
    err = y - truth[:, None, :]
    return np.stack([np.abs(err).mean((0, 2)), np.sqrt((err**2).mean((0, 2)))], axis=1)


def verify(smoke=False):
    corrector = WCRC().load(ROOT / "refit_kernel.json")
    with (ROOT / "data/cells.csv").open(encoding="utf-8-sig") as src:
        refs = {(r["region"], r["model"], r["method"]): r for r in csv.DictReader(src)}
    gains, days = [], 0
    with np.load(ROOT / "data/test_inputs.npz") as z:
        for region in REGIONS[:1] if smoke else REGIONS:
            prefix = region + "_"
            p = {k[len(prefix) :]: z[k] for k in z.files if k.startswith(prefix)}
            models = list(p["models"])
            if smoke:
                j = models.index("GRU")
                p["raw"] = p["raw"][j : j + 1]
                models = ["GRU"]
            targets = p["targets"]
            if not np.all(np.diff(p["ready"]) >= 0):
                raise ValueError("Observation availability must be chronological")
            corrected = corrector.predict(p)
            raw = p["raw"][:, targets].transpose(1, 0, 2)
            truth = p["truth"][targets]
            a, b = scores(raw, truth), scores(corrected, truth)
            for j, model in enumerate(models):
                for method, values in (("raw", a[j]), ("prior", b[j])):
                    ref = refs[region, model, method]
                    if int(ref["days"]) != len(targets):
                        raise ValueError(f"Day count mismatch: {region} {model}")
                    np.testing.assert_allclose(
                        values,
                        [float(ref[k]) for k in ("MAE", "RMSE")],
                        atol=1e-4,
                        rtol=0,
                        err_msg=f"{region} {model} {method}",
                    )
            print(
                f"{region}: {len(targets)} days x {len(models)} models passed",
                flush=True,
            )
            gains.extend(100 * (1 - b / a))
            days += len(targets) * len(models)
    if (len(gains), days) != ((1, 334) if smoke else (49, 16583)):
        raise ValueError("Unexpected evaluation coverage")
    mae, rmse = np.mean(gains, axis=0)
    print(f"{days} model-days. Mean reduction: MAE {mae:.2f}%, RMSE {rmse:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="Run only NYIS with GRU (334 days)"
    )
    verify(parser.parse_args().smoke)
