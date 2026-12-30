from refit import np, regions, f, D, load, json, ProcessPoolExecutor
from separate import separate
import sys, os

outdir = D / "results"
kernel_dir = outdir if "--refitted" in sys.argv else D
new = json.loads((kernel_dir / "refit_kernel.json").read_text())
assert new["windows"] == [60] and new["mix"] == 0.5


def job(task):
    r, test = task
    if test:
        with np.load(D / "data/test_inputs.npz") as z:
            p = {k[len(r) + 1 :]: z[k] for k in z.files if k.startswith(r + "_")}
    else:
        p = load(r)
    t = p["targets"]
    dates = p["dates"][t]
    models = p["models"]
    if test:
        assert min(p["gate"][t]) > new["latest"]
    out = []
    for i, n in zip(t, f.schedule(p, 0)):
        X = f.inputs(p, i, n, 60)
        d, h, x, e, eta = X
        hol = np.r_[p["holiday"][n - 60 : n], p["holiday"][i]]
        raw = p["raw"][:, i]
        vals = [raw]
        A, W, B, e, R, fac = f.components(*X, hol, "surprise_type", new)
        vals.append(raw + f.predict_one((A, W, B, e, R, fac)))
        if test:
            nf = f.cov("surprise", d, h, np.zeros_like(x), e, eta, new, True)[1]
            wi, wc, _ = new["noise"]
            fixed = np.broadcast_to(eta * (wi * f.I + wc * f.C) / (wi + wc), R.shape)
            vals.extend(
                [
                    raw + f.predict_one((A, 0 * W, 0 * B, e, R, nf)),
                    raw + separate(A, W, B, e, R, fac),
                    raw + f.predict_one((A, W, B, e, fixed, np.ones_like(fac))),
                ]
            )
        out.append(np.stack(vals, axis=1))
    out = np.array(out)
    err = out - p["truth"][t, None, None, :]
    loss = np.stack([abs(err).mean(-1), (err**2).mean(-1)], -1)
    names = ["raw", "refit60", "minus_WCM", "minus_CHM", "minus_ANE"][: out.shape[2]]
    np.savez_compressed(
        outdir / (("test_" if test else "val_") + r + ".npz"),
        dates=dates,
        models=models,
        names=names,
        truth=p["truth"][t],
        pred=out,
        loss=loss,
    )


if __name__ == "__main__":
    outdir.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.getenv("WCRC_WORKERS", "3"))) as pool:
        list(pool.map(job, [(r, t) for t in [False, True] for r in regions]))
