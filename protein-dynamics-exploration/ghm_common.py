"""Shared data and read-out helpers for the geometric-horizon experiments (Exp 13 to 15).

System is chosen with the usual environment variables (POT, TAG, BETA). TREF overrides the
reference timescales, TRANS the number of training transitions.
"""
import os
import numpy as np
import torch
from common import assign, count_matrix, rev_T, FRAME, NX, NY, TAG, POT

T_REF = np.array([float(v) for v in os.environ["TREF"].split(",")] if "TREF" in os.environ
                 else {"three": [92.0], "two_slow": [29.2, 5.41]}[POT])
NT = len(T_REF)
TRANS = int(os.environ.get("TRANS", 200_000))
ref = np.load(f"ref{TAG}.npy")                      # (frames, walkers, 2), spacing FRAME
F, W, _ = ref.shape
n = NX * NY
_rng0 = np.random.default_rng(0)
xe = ref[_rng0.integers(0, F, 300_000), _rng0.integers(0, W, 300_000)]
a_e = assign(xe)
# Every visited cell is kept. A threshold of 10 starts (used in Exp 12 to 14 as first run) drops the
# barrier cells at the high barrier and biases the read-out there (audit finding).
keep = np.bincount(a_e, minlength=n) > 0
xe_t = torch.as_tensor(xe)


def top_eigs(C, kk):
    w = np.sort(np.real(np.linalg.eigvals(rev_T(C[np.ix_(kk, kk)]))))[::-1]
    return np.clip(w[1:1 + NT], 1e-6, 1 - 1e-9)


def eval_eigs(y):
    """Leading eigenvalues of the grid matrix built from evaluation starts xe and model outputs y."""
    C = count_matrix(a_e, assign(np.clip(np.nan_to_num(y), -3, 3)), n)
    return top_eigs(C, keep & (C.sum(1) + C.sum(0) > 0))


def ratio_lam(lam, lag_steps=1):
    return [float(v) for v in (-lag_steps * FRAME / np.log(lam)) / T_REF]


def ratio_mu(mu, g):
    """Timescale ratio from an eigenvalue of the geometric-horizon operator with discount g."""
    return ratio_lam(mu / ((1 - g) + g * mu))


def make_bursts(seed, n_steps, trans=None, return_index=False):
    """Bursts of n_steps steps, trans transitions in total; same draws as Exp 12 for a given seed."""
    rng = np.random.default_rng(1000 + seed)
    B = (trans or TRANS) // n_steps
    f0 = rng.integers(0, F - n_steps, B); w0 = rng.integers(0, W, B)
    out = ref[f0[:, None] + np.arange(n_steps + 1)[None], w0[:, None]]
    return (out, f0, w0) if return_index else out


def geometric_pairs(g, size, rng, max_k=2500):
    """True geometric-horizon pairs; needs long trajectories."""
    k = np.minimum(rng.geometric(1 - g, size) - 1, max_k)
    f = rng.integers(0, F - 1 - max_k, size); w = rng.integers(0, W, size)
    return ref[f, w], ref[f + 1 + k, w]


def chunked(fn, x, chunk=100_000):
    return torch.cat([fn(x[i:i + chunk]) for i in range(0, len(x), chunk)]).numpy()
