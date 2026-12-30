"""WCRC, Table 6. Run from Windows using Python 3.12, NumPy and threadpoolctl."""

import os, sys, time, gc, csv, json, ctypes, winreg, platform
from pathlib import Path

sys.dont_write_bytecode = True
base = Path(__file__).resolve().parent
for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
with winreg.OpenKey(
    winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
) as key:
    cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
proc = ctypes.windll.kernel32
handle = ctypes.c_void_p(-1)


def affinity():
    pm, sm = ctypes.c_size_t(), ctypes.c_size_t()
    if not proc.GetProcessAffinityMask(handle, ctypes.byref(pm), ctypes.byref(sm)):
        raise ctypes.WinError()
    return pm.value


assert affinity() & 4
if not proc.SetProcessAffinityMask(handle, ctypes.c_size_t(4)):
    raise ctypes.WinError()
assert affinity() == 4
import numpy as np

sys.path.insert(0, str(base.parent))
import engine as g
import threadpoolctl as pool

limits = pool.threadpool_limits(1)
old = json.loads((base / "environment_original.json").read_bytes())


def threads():
    return [
        {k: v for k, v in row.items() if k != "filepath"}
        for row in pool.threadpool_info()
    ]


print(cpu, affinity(), sys.version, np.__version__, threads(), flush=True)
assert threads() and all(r["num_threads"] == 1 for r in threads())
with np.load(base.parent / "data/test_inputs.npz") as z:
    p = {k[5:]: z[k] for k in z.files if k.startswith("NYIS_")}
j = list(p["models"]).index("GRU")
p["raw"] = p["raw"][j : j + 1]
t = p["targets"]
assert len(t) == 334
truth = p["truth"][t]
with np.load(base / "NYIS_GRU.npz") as z:
    np.testing.assert_array_equal(p["dates"][t], z["dates"])
    np.testing.assert_array_equal(truth, z["truth"])
    np.testing.assert_allclose(p["raw"][0, t], z["raw"], rtol=0, atol=1e-6)
    reference = z["prediction"]
pars = json.loads((base.parent / "refit_kernel.json").read_bytes())
with open(base.parent / "data/cells.csv", encoding="utf-8-sig") as src:
    ref = next(
        x
        for x in csv.DictReader(src)
        if (x["region"], x["model"], x["method"]) == ("NYIS", "GRU", "prior")
    )


def wcrc(i):
    n = np.searchsorted(p["ready"], p["gate"][i], side="right")
    X = g.inputs(p, i, n, 60)
    args = g.components(
        *X, np.r_[p["holiday"][n - 60 : n], p["holiday"][i]], "surprise_type", pars
    )
    return p["raw"][0, i] + g.predict_one(args)[0]


def measure(ids):
    gc.collect()
    start = time.perf_counter()
    y = np.stack([wcrc(i) for i in ids])
    elapsed = time.perf_counter() - start
    return elapsed, y


measure(t[:5])
rows = []
for rep in range(1, 4):
    elapsed, y = measure(t)
    mae = float(np.abs(y - truth).mean())
    rmse = float(np.sqrt(((y - truth) ** 2).mean()))
    diff = float(np.abs(y - reference).max())
    np.testing.assert_allclose(y, reference, rtol=0, atol=0.001)
    assert abs(mae - float(ref["MAE"])) < 1e-4 and abs(rmse - float(ref["RMSE"])) < 1e-4
    assert affinity() == 4 and all(r["num_threads"] == 1 for r in threads())
    rows.append(
        [rep, "WCRC", len(t), elapsed, 1000 * elapsed / len(t), mae, rmse, diff]
    )
    print(rows[-1], flush=True)
median = float(np.median([r[4] for r in rows]))
env = dict(
    cpu=cpu,
    affinity=affinity(),
    logical_cpu=2,
    threads=threads(),
    python=sys.version,
    numpy=np.__version__,
    threadpoolctl=pool.__version__,
    windows=platform.win32_ver(),
    warmup_days=5,
    days=len(t),
    rounds=3,
    start=str(p["dates"][t[0]]),
    end=str(p["dates"][t[-1]]),
    median_ms=median,
    original_cpu_match=cpu == old["cpu"],
    original_numpy_match=np.__version__ == old["numpy"],
    original_python_match=sys.version == old["python"],
    original_affinity_match=affinity() == old["affinity"],
)
print(env, flush=True)
output = base / "run"
output.mkdir(exist_ok=True)
with (output / "wcrc.csv").open("w", newline="", encoding="utf-8-sig") as dst:
    writer = csv.writer(dst)
    writer.writerow(
        ["round", "method", "days", "seconds", "ms", "MAE", "RMSE", "max_abs_diff_MW"]
    )
    writer.writerows(rows)
(output / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
np.savez_compressed(
    output / "NYIS_GRU.npz",
    dates=p["dates"][t],
    prediction=y,
    truth=truth,
    raw=p["raw"][0, t],
)
