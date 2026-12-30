import sys
from blocks import intervals
import pandas as pd, numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent
outdir = root / "results"
z = np.load(root / "data/updated_daily.npz")
L = z["losses"]
names = z["names"].tolist()
regs = z["regions"]
mods = z["models"]
F = np.full((344, 49, 4, 2), np.nan)
for j, r in enumerate(regs):
    x = np.load(outdir / f"test_{r}.npz")
    idx = (x["dates"].astype("datetime64[D]") - np.datetime64("2026-01-01")).astype(int)
    q = slice(7 * j, 7 * j + 7)
    np.testing.assert_array_equal(mods, x["models"])
    np.testing.assert_allclose(L[idx, q, -1], x["loss"][:, :, 0])
    F[idx, q] = x["loss"][:, :, 1:]
if "--refitted" not in sys.argv:
    np.testing.assert_allclose(F, z["abl"], atol=1e-4, rtol=1e-6)
np.testing.assert_array_equal(np.isnan(L[:, :, 0]), np.isnan(F[:, :, 0]))
L[:, :, 0] = F[:, :, 0]
np.savez_compressed(
    outdir / "updated_daily.npz",
    losses=L,
    abl=F,
    names=names,
    regions=regs,
    models=mods,
)


def score(a):
    v = np.nanmean(a, axis=0)
    v[:, :, 1] = np.sqrt(v[:, :, 1])
    return v


v = score(L)
gains = (1 - v / v[:, [-1]]) * 100
print("Mean percentage reductions relative to raw forecasts")
print(pd.DataFrame(gains.mean(0), names, columns=["MAE", "RMSE"]).round(4))
idx = pd.MultiIndex.from_product(
    [regs, mods, names], names=["region", "model", "method"]
)
reference = pd.read_csv(root / "data/cells.csv").set_index(idx.names).reindex(idx)
if "--refitted" not in sys.argv:
    np.testing.assert_allclose(
        v.reshape(-1, 2), reference[["MAE", "RMSE"]], atol=1e-4, rtol=0
    )
df = reference[["days", "configuration"]].copy()
df[["MAE", "RMSE"]] = v.reshape(-1, 2)
df[["MAE_vs_raw_pct", "RMSE_vs_raw_pct"]] = gains.reshape(-1, 2)
df.to_csv(outdir / "cells.csv")
out = []
for k in [7, 14, 28]:
    for family, a, ids in [
        ("main", L, names),
        ("abl", F, ["WCRC", "WCM", "CHM", "ANE"]),
    ]:
        d = intervals(a, score(a), ids, k, family)
        d["block"] = k
        out.append(d)
b = pd.concat(out)
b.to_csv(outdir / "stats.csv", index=False)
print(b.query('block==14 and metric=="MAE"').round(4).to_string(index=False))


for stage in ["val", "test"]:
    rows = []
    for r in regs:
        with np.load(outdir / (stage + "_" + r + ".npz")) as z:
            e = z["pred"] - z["truth"][:, None, None]
            np.testing.assert_allclose(abs(e).mean(-1), z["loss"][..., 0])
            np.testing.assert_allclose((e**2).mean(-1), z["loss"][..., 1])
            u = z["loss"].mean(0)
            u[..., 1] = np.sqrt(u[..., 1])
            for i, m in enumerate(z["models"]):
                row = {"region": r, "model": m}
                for j, k in enumerate(z["names"]):
                    for b, key in enumerate(["MAE", "RMSE"]):
                        row[k + "_" + key] = u[i, j, b]
                        row[k + "_" + key + "gain"] = 100 * (
                            1 - u[i, j, b] / u[i, 0, b]
                        )
                rows.append(row)
    pd.DataFrame(rows).to_csv(outdir / (stage + "_summary.csv"), index=False)
