"""Fit on prior observations and apply frozen WCRC settings to dated forecasts."""

from refit import np, json, f, evaluate, reduce, minimize, initial, decode, BOUNDS, MODE
from pathlib import Path


class WCRC:
    def __init__(self):
        self.params = None

    @staticmethod
    def _prepare(data):
        p = {k: np.asarray(v) for k, v in data.items()}
        if p["raw"].ndim == 2:
            p["raw"] = p["raw"][None]
        m, n, h = p["raw"].shape
        if h != 24 or p["weather"].shape != (n, 24, 4) or p["truth"].shape != (n, 24):
            raise ValueError("Check panel dimensions")
        p["days"] = p["dates"].astype("datetime64[D]").astype(int)
        p["holiday"] = p["holiday"].astype(bool)
        p["nonwork"] = p["holiday"] | ((p["days"] + 3) % 7 >= 5)
        for k in ("days", "ready", "gate"):
            if len(p[k]) != n or not (np.diff(p[k]) > 0).all():
                raise ValueError(
                    "Dates, issue times and availability times must increase"
                )
        t = p["targets"]
        if not len(t) or min(t) < 0 or max(t) >= n or not np.all(np.diff(t) > 0):
            raise ValueError("Check target indices")
        p["ns"] = f.schedule(p, 0)
        return p

    def fit(self, validation_data):
        # A single panel or a list of panels with one or more forecasters each.
        panels = [
            self._prepare(a)
            for a in (
                validation_data
                if isinstance(validation_data, (tuple, list))
                else [validation_data]
            )
        ]
        size = sum(len(p["raw"]) for p in panels)
        for p in panels:
            t = p["targets"]
            p["label"] = p["truth"][t][None] - p["raw"][:, t]
            den = abs(p["label"]).sum((1, 2))
            if not np.all(np.isfinite(den) & (den > 0)):
                raise ValueError("Missing labels or zero baseline error")
            p["scale"] = 1 / (size * den[:, None])
        latest = max(int(p["ready"][p["targets"]].max()) for p in panels)
        self.trace = []
        accepted = []

        def fun(t):
            y, g = reduce(t, [evaluate(t, p, range(len(p["targets"]))) for p in panels])
            self.trace.append(
                dict(
                    objective=float(y),
                    theta=t.tolist(),
                    noise=decode(t)[11:14].tolist(),
                    extra=decode(t)[14:].tolist(),
                )
            )
            print(len(self.trace), self.trace[-1], flush=True)
            return y, g

        a = minimize(
            fun,
            np.zeros(19),
            jac=True,
            method="L-BFGS-B",
            callback=lambda x: accepted.append(len(self.trace)),
            bounds=BOUNDS,
            options=dict(maxiter=18, maxls=12, gtol=1e-5, ftol=1e-7),
        )
        if not np.isfinite(a.fun) or (not a.success and a.nit < 18):
            raise ArithmeticError(a.message)
        v = decode(a.x)
        self.params = dict(
            initial=initial.tolist(),
            local="base",
            weights=v[:11].tolist(),
            effective=((initial + v[:11]) / 2).tolist(),
            noise=v[11:14].tolist(),
            extra=v[14:].tolist(),
            mode=MODE,
            logits=a.x[11:14].tolist(),
            latest=latest,
            accepted=accepted,
            reason=str(a.message),
        )
        return self

    def load(self, params):
        self.params = json.loads(Path(params).read_text())
        return self

    def predict(self, test_data):
        if self.params is None:
            raise ValueError("Call fit or load first")
        p = self._prepare(test_data)
        if p["gate"][p["targets"][0]] <= self.params["latest"]:
            raise ValueError("Targets precede fit cutoff")
        ret = []
        for i, n in zip(p["targets"], p["ns"]):
            X = f.inputs(p, i, n, 60)
            if not all(np.isfinite(a).all() for a in X):
                raise ValueError(
                    "Some released history or forecast variables are missing"
                )
            hol = np.r_[p["holiday"][n - 60 : n], p["holiday"][i]]
            ret.append(
                p["raw"][:, i]
                + f.predict_one(f.components(*X, hol, "surprise_type", self.params))
            )
        return np.stack(ret)
