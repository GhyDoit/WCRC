# WCRC 60-day forecasting engine, with the noise coefficients in Eq. (8).
import numpy as np, sys

f = sys.modules[__name__]
WIN = (60,)
DAY = 86400000000000
I = np.eye(24)
DIST = abs(np.arange(24)[:, None] - np.arange(24))
from functools import lru_cache


@lru_cache(maxsize=16)
def matrices(rc, rh, tc, th):
    C = (1 - rc) * I + rc * np.exp(-DIST / tc)
    H = (1 - rh) * I + rh * np.exp(-DIST / th)
    eig, vec = np.linalg.eigh(C)
    return C, H, (vec / np.sqrt(eig)) @ vec.T


def configure(par):
    global C, SLOW, WHITE
    C, SLOW, WHITE = matrices(*par[:4])
    return C, SLOW


WVAR = np.array(
    [0.7071067811865476, 0.408248290463863, 0.408248290463863, 0.408248290463863]
)


def swap(x):
    return x.swapaxes(-2, -1)


def scatter(e, days):
    x = np.diff(e, axis=1)[:, np.diff(days) == 1]
    m = x.shape[1]
    total = swap(x) @ x
    tr = total.trace(axis1=1, axis2=2) / 24
    ok = tr > 2 * m * 1e-12
    s = total / np.where(ok, tr, 1)[:, None, None]
    s[~ok] = I
    return s, None


def noise(S, scale, weights):
    wi, wc, ws = weights
    return scale * (wi * I + wc * C + ws * S)


def basis(K, R):
    d, u = np.linalg.eigh(K[:-1, :-1])
    v, V = np.linalg.eigh(WHITE @ R @ WHITE)
    P = WHITE @ V
    inv = 1 / (d[:, None] + v[:, None, :])

    def precondition(x):
        return u @ (((u.T @ x @ P) * inv) @ swap(P))

    return precondition


def schedule(q, delay):
    ready = q["ready"] + DAY * delay
    idx = q["targets"]
    ns = np.searchsorted(ready, q["gate"][idx], side="right")
    assert (ns >= max(WIN)).all() and (ns <= idx).all() and (ns >= ns[0]).all()
    assert (ready[ns - 1] <= q["gate"][idx]).all() and (
        q["gate"][idx] < ready[ns]
    ).all()
    return ns


def inputs(q, i, n, width):
    ix = np.r_[n - width : n, i]
    return (
        q["days"][ix],
        q["nonwork"][ix],
        q["weather"][ix],
        q["truth"][n - width : n] - q["raw"][:, n - width : n],
        1 + min(1, max(0, (int(q["days"][i] - q["days"][n - 1]) - 2) / 7)),
    )


def standard(x):
    h = x[:-1]
    s = h.std(0)
    return (x - h.mean(0)) / np.where(s > 1.0e-8, s, 1.0)


def local(x, z, mode):
    assert mode == "base"
    return z


def kernels(d, h, x, mode, pars):
    if mode.startswith("learn"):
        sub = pars["local"]
        coef = np.array(pars["weights"])
        if mode == "learn_half":
            coef = (coef + np.array(pars["initial"])) / 2
        c, lag, cal, lin, rbf = coef[:5]
        var = coef[5:9]
        tau, ell = coef[9:]
    else:
        sub = mode
        c, lag, cal, lin, rbf = 0.30, 0.15, 0.15, 0.12, 0.15
        var = f.WVAR**2
        tau = 21.0
        ell = 1.0

    def wx(g):
        b = g.diagonal()
        return lin * g + rbf * np.exp(
            -0.5 * np.maximum(b[:, None] + b - 2 * g, 0) / ell**2
        )

    A = c + lag * np.exp(-abs(d[:, None] - d) / tau) + cal * (h[:, None] == h)
    z = np.clip(standard(x.reshape(-1, 4, 6, 4).mean(2)), -3, 3)
    L = local(x, z, sub) * np.sqrt(var)
    v = (z * np.sqrt(var)).reshape(len(d), 16) / 2
    u = L.transpose(1, 0, 2).reshape(-1, 4)
    return A, wx(v @ v.T), wx(u @ u.T).reshape(4, len(d), 4, len(d))


def settings(label):
    if label in ["base", "learn_half"]:
        return "plain", False, False, label != "base"
    return label.split("_")[0], "_type" in label, "_mad" in label, "_fixed" not in label


def weather_dist(x, pars, learn):
    var = (
        (np.array(pars["weights"][5:9]) + pars["initial"][5:9]) / 2
        if learn
        else f.WVAR**2
    )
    z = np.clip(standard(x.reshape(-1, 4, 6, 4).mean(2)), -3, 3)
    Z = (z * np.sqrt(var) / 2).reshape(len(x), 16)
    g = Z @ Z.T
    return np.maximum(0, g.diagonal()[:, None] + g.diagonal() - 2 * g)


def cov(n, d, h, x, e, eta, pars, learn):
    s = f.scatter(e, d[:-1])[0]
    R = f.noise(s, eta, pars["noise"])
    if n == "plain":
        return R, None
    ds = weather_dist(x, pars, learn)
    if n in ("target", "stable"):
        valid = np.diff(d[:-1]) == 1
        diff = np.diff(e, axis=1)[:, valid]
        distance = (
            0.5 * (ds[-1, :-2] + ds[-1, 1:-1]) if n == "target" else np.diag(ds, 1)[:-1]
        )
        w = np.exp(-distance[valid])
        q = (swap(diff) * w) @ diff
        tr = q.trace(axis1=1, axis2=2)[:, None, None] / 24
        weighted = np.where(tr > 1e-10, q / np.maximum(tr, 1e-10), s)
        return f.noise(0.5 * (s + weighted), eta, pars["noise"]), None
    # Compare only already available historical records; exclude each day's own error from its local center.
    g = np.exp(-ds[:-1, :-1]) * np.where(
        h[:-1, None] == h[None, :-1], 1.0, pars["extra"][4]
    )
    np.fill_diagonal(g, 0)
    g /= g.sum(-1, keepdims=True)
    innov = e - g @ e
    mag = np.mean(abs(innov), axis=2)
    if n == "variance":
        power = mag**2
        scale = (g @ power[..., None])[..., 0]
        overall = power.mean(1, keepdims=True)
        ratio = (scale + 0.00000001) / (overall + 0.00000001)
        fac = np.clip(0.5 + 0.5 * ratio, 0.55, 2.0)
    elif n == "surprise":
        # Robust scale floor, estimated from the same rolling window.
        expected = (g @ mag[..., None])[..., 0]
        ratio = mag / np.maximum(
            0.5 * expected + 0.5 * np.median(mag, axis=1, keepdims=True), 1.0e-8
        )
        fac = np.clip(ratio / 1.5, 1.0, 3.0) ** 1.5
    else:
        raise ValueError(n)
    return R, fac[..., None]


def components(d, h, x, e, eta, hol, label, pars):
    configure(pars["extra"])
    n, typ, clip, learn = settings(label)
    R, factor = cov(n, d, h, x, e, eta, pars, learn)
    if typ:
        dow = (d + 3) % 7
        h = np.where(hol, 3, np.where(dow == 5, 1, np.where(dow == 6, 2, 0)))
    if clip:
        med = np.median(e, axis=1, keepdims=True)
        sd = 1.4826 * np.median(abs(e - med), axis=1, keepdims=True)
        delta = np.where(sd > 1e-8, 3 * sd, np.inf)
        e = np.clip(e, med - delta, med + delta)
    A, W, B = kernels(d, h, x, "learn_half" if learn else "base", pars)
    return A, W, B, e, R, factor


def op(a, w, B):
    n = len(a) - 1
    row = B[:, :, :, :-1].transpose(2, 0, 1, 3).copy()
    train = row[:, :, :n].reshape(4, 4 * n, n)
    query = row[:, :, -1]
    hour = SLOW.reshape(4, 6, 4, 6).transpose(0, 2, 1, 3).copy()

    def apply(x, test=False):
        s = slice(-1, None) if test else slice(None, -1)
        m = 1 if test else n
        ans = a[s, :-1] @ x @ C + (0.5 * w[s, :-1] @ x) @ SLOW
        inp = x.reshape(len(x), n, 4, 6).transpose(2, 0, 1, 3)
        response = (
            ((query if test else train)[:, None] @ inp).reshape(4, len(x), 4, m, 6)
            @ hour[:, None]
        ).sum(0)
        return ans + 0.5 * response.transpose(0, 2, 1, 3).reshape(len(x), m, 24)

    return apply


def predict_one(args):
    A, W, B, e, R, fac = args
    assert fac is not None
    # Symmetric scaling of the day axis gives an identical system with constant noise.
    u = 1 / np.sqrt(fac)
    mult = op(A, W, B)
    pre = f.basis(A + W, R)

    def dot(x, y):
        return np.einsum("mij,mij->m", x, y)[:, None, None]

    def apply(v):
        return u * mult(u * v) + v @ R

    rhs = u * e
    z = pre(rhs)
    r = rhs - apply(z)
    p = pre(r)
    rz = dot(r, p)
    tol = np.maximum(dot(rhs, rhs), 1.0e-30) * 1.0e-16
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
    return mult(u * z, True)[:, 0]
