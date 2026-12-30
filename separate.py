from pathlib import Path
import os

for k in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
import numpy as np
import engine as g

D = Path(__file__).resolve().parent


def separate(A, W, B, e, R, fac):
    # Solve all 24 independent day systems, sharing a spectral factorization within each block.
    K = A + 0.5 * W + 0.5 * B[np.arange(4), :, np.arange(4), :]
    u = 1 / np.sqrt(fac[:, None])
    d, V = np.linalg.eigh(u * K[:, :-1, :-1] * g.swap(u))
    q = (K[:, None, -1, :-1] * g.swap(u)) @ V
    reg = R.diagonal(axis1=1, axis2=2).reshape(len(e), 4, 1, 6)
    rhs = u * e.reshape(len(e), len(A) - 1, 4, 6).swapaxes(1, 2)
    return (q @ ((g.swap(V) @ rhs) / (d[..., None] + reg))).reshape(len(e), 24)
