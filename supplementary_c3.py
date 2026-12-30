"""Replay the four parameter schemes in Supplementary Section C.3 from archived fits."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from blocks import intervals
from wcrc import WCRC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SCHEMES = ("fixed", "hour", "day", "both")


def replay(region):
    with np.load(DATA / "test_inputs.npz") as z:
        prefix = region + "_"
        p = {k[len(prefix) :]: z[k] for k in z.files if k.startswith(prefix)}
    t = p["targets"]
    days = (p["dates"][t].astype("datetime64[D]") - np.datetime64("2026-01-01")).astype(
        int
    )
    variants = json.loads((DATA / "c3.json").read_text())
    model = WCRC().load(ROOT / "refit_kernel.json")
    joint = model.params
    common = {k: joint[k] for k in ("initial", "local", "latest")}
    losses = []
    for scheme in SCHEMES:
        # All fits use the same initial kernel, window and validation cutoff.
        model.params = joint if scheme == "both" else {**common, **variants[scheme]}
        error = model.predict(p) - p["truth"][t, None, :]
        losses.append(np.stack([abs(error).mean(-1), (error**2).mean(-1)], axis=-1))
    return days, p["models"], np.stack(losses, axis=2)


def score(loss):
    values = np.nanmean(loss, axis=0)
    values[..., 1] = np.sqrt(values[..., 1])
    return values


def main():
    with np.load(DATA / "updated_daily.npz") as z:
        regions, models, names = z["regions"], z["models"], z["names"].tolist()
        archived = z["losses"]
    raw = archived[:, :, names.index("raw")]
    loss = np.full((*raw.shape[:2], len(SCHEMES), 2), np.nan)
    with ProcessPoolExecutor(int(os.getenv("WCRC_WORKERS", "3"))) as pool:
        for j, (days, order, values) in enumerate(pool.map(replay, regions)):
            np.testing.assert_array_equal(order, models)
            start = j * len(models)
            loss[days, start : start + len(models)] = values
    np.testing.assert_array_equal(
        np.isfinite(loss), np.broadcast_to(np.isfinite(raw[:, :, None]), loss.shape)
    )
    np.testing.assert_allclose(
        loss[:, :, -1], archived[:, :, names.index("prior")], rtol=1e-6, atol=1e-4
    )

    # Average percentage reductions across region-model pairs, after taking RMSE.
    scores = score(loss)
    gains = 100 * (1 - scores / score(raw)[:, None])
    summary = pd.DataFrame(
        gains.mean(0), index=SCHEMES, columns=["MAE_gain_pct", "RMSE_gain_pct"]
    )
    # The paired comparison uses the fixed scheme as its reference, not raw forecasts.
    pair = intervals(
        loss[:, :, [-1, 0]], scores[:, [-1, 0]], ["both", "fixed"], 14, "single"
    )
    pair = pair[["metric", "gain", "ci_low", "ci_high"]]
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "c3.csv", index_label="scheme")
    pair.to_csv(out / "c3_paired.csv", index=False)
    print("Supplementary Section C.3: reductions vs. uncorrected forecasts (%)")
    print(summary.round(3).to_string())
    print("Joint vs. fixed, 14-day paired blocks (%)")
    print(pair.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
