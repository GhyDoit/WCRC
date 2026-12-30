from refit import archived, regions, D, np, json, f, ProcessPoolExecutor
import pandas as pd
import sys, os

fits = D / "results" if "--refitted" in sys.argv else D / "data/annual"


def calc(q):
    year, r = q
    p = archived(year, r)
    idx = p["targets"]
    ix = idx[p["dates"][idx] <= f"{year}-12-10"]
    assert np.all(p["dates"][ix] >= f"{year}-01-01")
    a = json.loads((fits / f"kernel_{year}.json").read_bytes())
    assert a["latest"] < min(p["gate"][ix]) and a["windows"] == [60]
    out = []
    for i, n in zip(ix, f.schedule(p, 0)):
        assert n >= 60 and p["ready"][n - 1] <= p["gate"][i] < p["ready"][n]
        X = f.inputs(p, i, n, 60)
        hol = np.r_[p["holiday"][n - 60 : n], p["holiday"][i]]
        row = [p["raw"][0, i]]
        A, W, B, e, R, fac = f.components(*X, hol, "surprise_type", a)
        np.testing.assert_allclose(
            R, f.noise(f.scatter(e, X[0][:-1])[0], X[-1], a["noise"])
        )
        row.append(row[0] + f.predict_one((A, W, B, e, R, fac))[0])
        out.append(row)
    out = np.array(out)
    truth = p["truth"][ix]
    np.savez_compressed(
        D / "results" / f"{year}_{r}.npz",
        dates=p["dates"][ix],
        truth=truth,
        pred=out,
        methods=["raw", "annual"],
    )
    print(year, r, len(ix), flush=True)


def summarize():
    rows = []
    stats = []
    for y in range(2023, 2027):
        days = (pd.Timestamp(f"{y}-12-10") - pd.Timestamp(f"{y}-01-01")).days + 1
        err = np.full((days, 7, 2, 2), np.nan)
        for j, r in enumerate(regions):
            z = np.load(D / "results" / f"{y}_{r}.npz")
            idx = (
                z["dates"].astype("datetime64[D]") - np.datetime64(f"{y}-01-01")
            ).astype(int)
            e = z["pred"] - z["truth"][:, None]
            err[idx, j, :, 0] = abs(e).mean(-1)
            err[idx, j, :, 1] = (e * e).mean(-1)
        mean = np.nanmean(err, axis=0)
        mean[..., 1] = np.sqrt(mean[..., 1])
        gain = 100 * (1 - mean[:, 1:] / mean[:, :1])
        for j, r in enumerate(regions):
            n = np.isfinite(err[:, j, 0, 0]).sum()
            rows.append([y, r, n, *mean[j].ravel(), *gain[j].ravel()])
        rng = np.random.default_rng(20261210)
        draws = []
        mat = np.nan_to_num(err).reshape(days, -1)
        for _ in range(100):
            ix = (
                (rng.integers(days, size=(200, (days + 13) // 14, 1)) + np.arange(14))
                % days
            ).reshape(200, -1)[:, :days]
            w = (
                np.bincount(
                    (ix + np.arange(200)[:, None] * days).ravel(), minlength=200 * days
                )
                .reshape(200, days)
                .astype(float)
            )
            m = (w @ mat).reshape(200, 7, 2, 2)
            assert np.all(m > 0)
            m[..., 1] = np.sqrt(m[..., 1])
            draws.append(100 * (1 - m[:, :, 1:] / m[:, :, :1]).mean(1))
        lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
        for k, scheme in enumerate(["annual"]):
            for j, metric in enumerate(["MAE", "RMSE"]):
                stats.append(
                    [
                        y,
                        scheme,
                        metric,
                        int(np.isfinite(err[:, :, 0, 0]).sum()),
                        gain[:, k, j].mean(),
                        lo[k, j],
                        hi[k, j],
                        int((gain[:, k, j] > 0).sum()),
                    ]
                )
    a = pd.DataFrame(
        rows,
        columns="year region days raw_MAE raw_RMSE annual_MAE annual_RMSE annual_gain_MAE annual_gain_RMSE".split(),
    )
    s = pd.DataFrame(stats, columns="year scheme metric n gain lo hi wins".split())
    a.to_csv(D / "results/regions.csv", index=False)
    s.to_csv(D / "results/annual.csv", index=False)
    print(
        a.pivot(index="region", columns="year", values="annual_gain_MAE")
        .loc[regions]
        .round(3)
    )
    print(s.round(4).to_string(index=False))

    if "--refitted" not in sys.argv:
        reference = pd.read_csv(D / "data/annual/regions.csv")
        pd.testing.assert_frame_equal(
            a, reference, check_dtype=False, atol=1e-4, rtol=0
        )
    assert len(a) == 28 and a.days.sum() == 9470


if __name__ == "__main__":
    (D / "results").mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv("WCRC_WORKERS", "3"))) as pool:
        list(pool.map(calc, [(y, r) for y in range(2023, 2027) for r in regions]))
    summarize()
