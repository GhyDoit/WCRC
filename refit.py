from pathlib import Path
import os, time, json, sys

for var in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[var] = "1"
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

D = Path(__file__).resolve().parent
regions = ["NYIS", "ON", "BR_SE", "DE", "FR", "ES", "NL"]
import engine as f
from engine import np, op, swap
from engine import standard
from scipy.optimize import minimize

initial = np.r_[0.30, 0.15, 0.15, 0.12, 0.15, 0.5, 1 / 6, 1 / 6, 1 / 6, 21.0, 1.0]
MODE = "both"
YEAR = int(os.getenv("WCRC_FIT_YEAR", "0"))
if YEAR and YEAR not in range(2023, 2027):
    raise ValueError("Unexpected year")
OUT = D / "results"
DATA = D / "data"

BOUNDS = (
    [(-1.6, 1.6)] * 10
    + [(-1.2, 1.2)]
    + [(-1.6, 1.6)] * 3
    + [(-4.0, 4.0)] * 2
    + [(-1.6, float(np.log(24.0)))] * 2
    + [(-4.0, 4.0)]
)


def decode(t):
    v = initial * np.exp(t[:11])
    v[:5] *= 0.87 / v[:5].sum()
    v[5:9] /= v[5:9].sum()
    q = np.exp(t[11:14] - np.max(t[11:14]))
    a = 1 / (1 + np.exp(-t[[14, 15, 18]]))
    hours = [a[0], a[1], *np.exp(t[16:18])]
    return np.r_[v, q / q.sum(), hours, a[2]]


def archived(y, r):
    with np.load(DATA / "annual" / f"{y}_{r}.npz") as z:
        p = {k: z[k] for k in z.files if k != "log"}
    p["days"] = p["dates"].astype("datetime64[D]").astype(int)
    p["nonwork"] = p["holiday"].astype(bool) | ((p["days"] + 3) % 7 >= 5)
    assert np.all(np.diff(p["days"]) > 0) and np.all(np.diff(p["ready"]) > 0)
    return p


def annual_panel(r):
    p = archived(YEAR, r)
    start = p["targets"][0]
    gate = p["gate"][start]
    assert all(p["dates"][:start] < f"{YEAR}-01-01")
    p = {
        k: (v[:, :start] if k == "raw" else v[:start])
        for k, v in p.items()
        if k != "targets"
    }
    p["first_test_gate"] = gate
    p["targets"] = np.flatnonzero(
        (p["dates"] >= f"{YEAR - 1}-09-01") & (p["dates"] <= f"{YEAR - 1}-12-24")
    )[::3]
    p["ns"] = f.schedule(p, 0)
    p["label"] = p["truth"][p["targets"]][None] - p["raw"][:, p["targets"]]
    p["scale"] = 1 / (len(regions) * abs(p["label"]).sum((1, 2))[:, None])
    assert p["ready"][p["targets"]].max() < p["first_test_gate"]
    return p


def panel(r):
    if YEAR:
        return annual_panel(r)
    with np.load(DATA / "validation_inputs.npz") as z:
        p = {k[len(r) + 1 :]: z[k] for k in z.files if k.startswith(r + "_")}
    with np.load(DATA / "holiday_2025.npz") as z:
        p["holiday"] = z[r]
    assert max(p["dates"]) <= "2025-12-24"
    p["targets"] = np.flatnonzero(
        (p["dates"] >= "2025-09-01") & (p["dates"] <= "2025-12-24")
    )[::3]
    p["ns"] = f.schedule(p, 0)
    p["label"] = p["truth"][p["targets"]][None] - p["raw"][:, p["targets"]]
    p["scale"] = 1 / (49 * abs(p["label"]).sum((1, 2))[:, None])
    assert p["ready"][p["targets"]].max() < p["first_test_gate"]
    return p


def prep(p, i, n, w):
    d, h, x, e, eta = f.inputs(p, i, n, w)
    hol = np.r_[p["holiday"][n - w : n], p["holiday"][i]]
    dow = (d + 3) % 7
    kind = np.where(hol, 3, np.where(dow == 5, 1, np.where(dow == 6, 2, 0)))
    R = (eta, f.scatter(e, d[:-1])[0])
    z = np.clip(standard(x.reshape(-1, 4, 6, 4).mean(2)), -3, 3)
    v = z.transpose(2, 1, 0).reshape(4, -1, 1)
    u = z.transpose(2, 0, 1) / 2

    def features(x):
        g = x @ swap(x)
        dg = np.diagonal(g, axis1=1, axis2=2)
        return g, np.maximum(dg[:, :, None] + dg[:, None, :] - 2 * g, 0.0)

    return (
        abs(d[:, None] - d),
        1.0 * (kind[:, None] == kind),
        features(u),
        features(v),
        e,
        R,
        h[:-1],
    )


def day_scale(var, ds, e, h, lam):
    # Original noise rule uses the binary nonwork flag. The signal kernel uses four day types.
    ds = ds[:, :-1, :-1]
    G = np.exp(-np.einsum("v,vij->ij", var, ds)) * np.where(h[:, None] == h, 1.0, lam)
    np.fill_diagonal(G, 0.0)
    G /= G.sum(-1, keepdims=True)
    inn = e - G @ e
    m = abs(inn).mean(-1)
    idx = np.argsort(m, axis=1)
    n = m.shape[1]
    cen = idx[:, [(n - 1) // 2, n // 2]]
    base = 0.5 * (m @ G.T + np.median(m, axis=1, keepdims=True))
    b = np.maximum(base, 1e-8)
    ratio = m / (1.5 * b)
    fac = np.clip(ratio, 1.0, 3.0) ** 1.5
    # All four weather weights affect the normalized similarities, magnitude, median and clipping.
    dg = G[None] * ((ds * G[None]).sum(-1, keepdims=True) - ds)
    logg = (h[:, None] != h) / lam
    dg = np.concatenate([dg, (G * (logg - (G * logg).sum(-1, keepdims=True)))[None]])
    dm = -(np.sign(inn)[None] * (dg[:, None] @ e[None])).mean(-1)
    dmed = np.take_along_axis(dm, cen[None], axis=2).mean(-1, keepdims=True)
    db = 0.5 * (dm @ G.T + m @ swap(dg) + dmed) * (base > 1.0e-8)
    df = (
        (dm / 1.5 - ratio * db) / b * 1.5 * np.sqrt(ratio) * ((ratio > 1) & (ratio < 3))
    )
    return fac[..., None], df


def solve(rhs, mul, pre, R, u):
    def dot(x, y):
        return np.einsum("mij,mij->m", x, y)[:, None, None]

    def apply(x):
        return u * mul(u * x) + x @ R

    rhs = u * rhs
    z = pre(rhs)
    r = rhs - apply(z)
    p = pre(r)
    rz = dot(r, p)
    tol = np.maximum(dot(rhs, rhs), 1.0e-30) * 1.0e-20
    for it in range(120):
        v = apply(p)
        step = rz / np.maximum(dot(p, v), 1.0e-280)
        z += step * p
        r -= step * v
        if (dot(r, r) <= tol).all():
            break
        v = pre(r)
        new = dot(r, v)
        p = v + (new / np.maximum(rz, 1.0e-280)) * p
        rz = new
    else:
        raise ArithmeticError("PCG")
    return u * z


def forward(params, b):
    dt, cal, allwx, seg, e, R, h = b
    m, n, _ = e.shape
    c, lag, typ, lin, rbf = params[:5]
    var = params[5:9]
    tau, ell = params[9:11]
    C, SLOW = f.configure(params[14:])
    eta, S = R
    R = f.noise(S, eta, params[11:14])
    age = np.exp(-dt / tau)
    A = c + lag * age + typ * cal
    deriv = np.zeros(19)

    def kernel(pair):
        dot, ds = pair
        g = np.einsum("i,ijk->jk", var, dot)
        dist = np.einsum("i,ijk->jk", var, ds) / ell**2
        b = np.exp(-0.5 * dist)

        def grad(J):
            deriv[3] += np.sum(J * g)
            deriv[4] += np.sum(J * b)
            deriv[5:9] += lin * np.einsum(
                "ij,kij->k", J, dot
            ) - 0.5 * rbf / ell**2 * np.einsum("ij,kij->k", J * b, ds)
            deriv[10] += rbf / ell * np.sum(J * b * dist)

        return lin * g + rbf * b, grad

    W, dw = kernel(allwx)
    V, dv = kernel(seg)
    B = V.reshape(4, n + 1, 4, n + 1)
    mul = op(A, W, B)
    pre = f.basis(A + W, R)

    fac, df = day_scale(var, allwx[1], e, h, params[18])
    u = 1 / np.sqrt(fac)
    x = solve(e, mul, pre, R, u)

    def backward(grad):
        H = SLOW.reshape(4, 6, 4, 6)
        # Reverse action of the target-to-history covariance.
        q = (
            A[-1, :n, None] * (grad @ C)[:, None, :]
            + 0.5 * W[-1, :n, None] * (grad @ SLOW)[:, None, :]
        )
        tmp = np.einsum("mti,tibj->mtbj", grad.reshape(m, 4, 6), H)
        q += 0.5 * np.einsum("mtbj,tbk->mkbj", tmp, B[:, -1, :, :n]).reshape(m, n, 24)
        y = solve(q, mul, pre, R, u)
        L = np.concatenate([-y, grad[:, None, :]], 1)
        X = x.transpose(1, 0, 2).reshape(n, -1)

        def proj(K):
            return (L @ K).transpose(1, 0, 2).reshape(n + 1, -1) @ X.T

        a = proj(C)
        deriv[0] = a.sum()
        deriv[1] = (a * age[:, :n]).sum()
        deriv[2] = (a * cal[:, :n]).sum()
        deriv[9] = lag / tau**2 * np.sum(a * age[:, :n] * dt[:, :n])
        dw(0.5 * np.pad(proj(SLOW), ((0, 0), (0, 1))))
        U = np.einsum("mqti,tibj->tbqmj", L.reshape(m, n + 1, 4, 6), H).reshape(
            4, 4, n + 1, m * 6
        )
        Xb = x.reshape(m, n, 4, 6).transpose(2, 1, 0, 3).reshape(4, n, m * 6)
        j = np.zeros_like(B)
        j[:, :, :, :n] = 0.5 * (U @ swap(Xb)).transpose(0, 2, 1, 3)
        dv(j.reshape(V.shape))
        deriv[[5, 6, 7, 8, 18]] -= np.einsum("vmn,mn->v", df, (y * (x @ R)).sum(-1))
        J = -eta * (swap(x) @ (fac * y)).sum(0)
        deriv[11:14] = [
            np.trace(J),
            np.sum(J * C),
            -eta * np.sum((swap(x) @ (fac * y)) * S),
        ]
        # Calendar path and noise path both depend on C. H appears in both weather terms.
        gc = (swap(L) @ (A[:, :n] @ x)).sum(0) + params[12] * J
        gh = 0.5 * (swap(L) @ (W[:, :n] @ x)).sum(0)
        block = B[:, :, :, :n].transpose(0, 2, 1, 3)
        xin = x.reshape(m, n, 4, 6).transpose(2, 1, 0, 3).reshape(4, n, m * 6)
        projected = (block @ xin[None]).reshape(4, 4, n + 1, m, 6)
        gout = L.reshape(m, n + 1, 4, 6).transpose(2, 1, 0, 3)
        gh += 0.5 * np.einsum("anmi,abnmj->aibj", gout, projected).reshape(24, 24)
        for k, gm in enumerate((gc, gh)):
            r, tau0 = params[14 + k], params[16 + k]
            kernel = np.exp(-f.DIST / tau0)
            deriv[14 + k] = np.sum(gm * (kernel - f.I))
            deriv[16 + k] = np.sum(gm * r * kernel * f.DIST / tau0**2)
        return deriv

    return mul(x, True)[:, 0], backward


def one(params, windows, truth, scale):
    pred, back = zip(*(forward(params, b) for b in windows))
    # Only the 60-day forecast is used.
    err = np.mean(pred, axis=0) - truth
    grad = np.sign(err) * scale / len(pred)
    return (abs(err) * scale).sum(), sum(fn(grad) for fn in back)


def evaluate(t, p, indices):
    params = decode(t)
    a = 0.0
    v = np.zeros(19)
    for j in indices:
        i, n = p["targets"][j], p["ns"][j]
        windows = (prep(p, i, n, w) for w in f.WIN)
        loss, g = one(params, windows, p["label"][:, j], p["scale"])
        a += loss
        v += g
    return a, v


def reduce(t, outputs):
    loss = 0.0
    g = np.zeros(19)
    for l, h in outputs:
        loss += l
        g += h
    p = decode(t)
    for sl, c in [(slice(0, 5), 0.87), (slice(5, 9), 1.0), (slice(11, 14), 1.0)]:
        g[sl] -= p[sl] @ g[sl] / c
    for k in (14, 15, 18):
        g[k] *= 1 - p[k]
    return loss + 0.00035 * (t @ t), g * p + 0.0007 * t


@lru_cache(7)
def load(r):
    return panel(r)


def worker(task):
    t, r, indices = task
    return evaluate(t, load(r), indices)


def reference(p, i, n, w, params):
    args = f.inputs(p, i, n, w)
    A, W, B, e, _, fac = f.components(
        *args,
        np.r_[p["holiday"][n - w : n], p["holiday"][i]],
        "surprise_type",
        dict(
            initial=params[:11],
            weights=params[:11],
            noise=params[11:14],
            extra=params[14:],
            local="base",
        ),
    )
    R = f.noise(f.scatter(e, args[0][:-1])[0], args[-1], params[11:14])
    return f.predict_one((A, W, B, e, R, fac))


def validate():
    t = np.linspace(-0.22, 0.22, 19)
    params = decode(t)
    rng = np.random.default_rng(442)
    checks = []
    diffs = []
    for r, j in [("NYIS", 0), ("FR", 14), ("BR_SE", 25)]:
        p = load(r)
        i = p["targets"][j]
        n = p["ns"][j]
        for w in f.WIN:
            x, _ = forward(params, prep(p, i, n, w))
            y = reference(p, i, n, w, params)
            diffs.append(abs(x - y).max())
            np.testing.assert_allclose(x, y, atol=2.0e-4, rtol=1e-6)

        def val(tt):
            return reduce(tt, [evaluate(tt, p, [j])])

        y, g = val(t)
        for v in rng.normal(size=(2, 19)):
            v /= np.linalg.norm(v)
            h = 1.0e-5
            num = (val(t + h * v)[0] - val(t - h * v)[0]) / (2 * h)
            checks.append(abs(num - g @ v))
            np.testing.assert_allclose(num, g @ v, atol=2e-8, rtol=1e-4)
    print(
        "checks: max forward error MW, max gradient error",
        max(diffs),
        max(checks),
        flush=True,
    )
    return float(max(diffs)), float(max(checks))


def train(nworkers=12):
    OUT.mkdir(exist_ok=True)
    trace_path = OUT / (f"trace_{YEAR}.json" if YEAR else "refit_trace.json")
    kernel_path = OUT / (f"kernel_{YEAR}.json" if YEAR else "refit_kernel.json")
    check = validate()
    base = {
        "lo": "2025-09-01",
        "hi": "2025-12-24",
        "sample_days": {
            "NYIS": 38,
            "ON": 38,
            "BR_SE": 38,
            "DE": 38,
            "FR": 36,
            "ES": 38,
            "NL": 38,
        },
    }
    counts = {r: len(load(r)["targets"]) for r in regions}
    if YEAR:
        base = dict(lo=f"{YEAR - 1}-09-01", hi=f"{YEAR - 1}-12-24")
        assert min(counts.values()) >= 26
    else:
        assert counts == base["sample_days"]
    tasks = [(r, list(range(j, counts[r], 4))) for r in regions for j in range(4)]
    start = time.time()
    history = []
    accepted = []
    with ProcessPoolExecutor(nworkers) as pool:

        def obj(t):
            pairs = pool.map(worker, [(t, r, k) for r, k in tasks])
            y, g = reduce(t, pairs)
            history.append(
                dict(
                    eval=len(history) + 1,
                    objective=float(y),
                    gradient_inf=float(abs(g).max()),
                    theta=t.tolist(),
                    noise=decode(t)[11:14].tolist(),
                    extra=decode(t)[14:].tolist(),
                    mae_gain=100 * (1 - y + 0.00035 * (t @ t)),
                )
            )
            print(
                "eval",
                len(history),
                "loss",
                round(y, 9),
                "noise",
                decode(t)[11:14],
                "params",
                decode(t)[14:],
                "elapsed",
                round(time.time() - start, 1),
                flush=True,
            )
            trace_path.write_text(json.dumps(history, indent=1))
            return y, g

        def cb(t):
            assert np.array_equal(t, history[-1]["theta"])
            accepted.append(len(history))

        res = minimize(
            obj,
            np.zeros(19),
            method="L-BFGS-B",
            jac=True,
            callback=cb,
            bounds=BOUNDS,
            options={"maxiter": 18, "ftol": 1e-7, "gtol": 1e-5, "maxls": 12},
        )
    assert np.isfinite(res.fun) and res.fun < history[0]["objective"]
    assert res.success or res.nit == 18, res.message
    rec = dict(
        initial=initial.tolist(),
        local="base",
        weights=decode(res.x)[:11].tolist(),
        effective=((decode(res.x)[:11] + initial) / 2).tolist(),
        lo=base["lo"],
        hi=base["hi"],
        sample_days=counts,
        latest=int(max(load(r)["ready"][load(r)["targets"]].max() for r in regions)),
        first_gate=int(min(load(r)["first_test_gate"] for r in regions)),
        steps=res.nit,
        reason=str(res.message),
        loss=res.fun,
        initial_loss=history[0]["objective"],
        checks=check,
        windows=list(f.WIN),
        day_types=4,
        noise=decode(res.x)[11:14].tolist(),
        extra=decode(res.x)[14:].tolist(),
        mode=MODE,
        logits=res.x[11:14].tolist(),
        accepted=accepted,
        day_scale="surprise",
        mix=0.5,
    )
    assert rec["latest"] < rec["first_gate"]
    kernel_path.write_text(json.dumps(rec, indent=2))
    print("complete", rec, flush=True)


if __name__ == "__main__":
    if "check" in sys.argv:
        validate()
    else:
        train(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
