"""Shared pieces for Exp 16 (high-barrier test with independent data and an unmasked read-out).

Run with BETA=4 (three-well potential). Nothing here reads the old reference trajectories.
"""
import numpy as np
from common import BETA, POT, simulate, assign, rev_T, FRAME, NX, NY, XLIM, YLIM

assert POT == "three"
NCELL = NX * NY


def V(x, y):
    """Three-well potential whose gradient is common.grad_V."""
    return (3 * np.exp(-x**2 - (y - 1 / 3) ** 2) - 3 * np.exp(-x**2 - (y - 5 / 3) ** 2)
            - 5 * np.exp(-(x - 1) ** 2 - y**2) - 5 * np.exp(-(x + 1) ** 2 - y**2)
            + 0.2 * x**4 + 0.2 * (y - 1 / 3) ** 4)


def eq_samples(size, seed, relax_frames=20, h=0.01):
    """Independent draws from the Boltzmann distribution (fine-grid cell chosen by its weight, uniform
    inside the cell), then a short relaxation with the integrator so that they follow its own
    stationary distribution."""
    rng = np.random.default_rng(seed)
    xs = np.arange(-2.8, 2.8, h); ys = np.arange(-2.2, 3.4, h)
    X, Y = np.meshgrid(xs + h / 2, ys + h / 2, indexing="ij")
    p = np.exp(-BETA * (V(X, Y) + 5.2)).ravel(); p /= p.sum()
    c = rng.choice(len(p), size, p=p)
    x0 = np.stack([X.ravel()[c] + rng.uniform(-h / 2, h / 2, size), Y.ravel()[c] + rng.uniform(-h / 2, h / 2, size)], 1)
    return simulate(size, relax_frames, seed=seed + 7, x0=x0)[-1]


def counts(a, b):
    return np.bincount(a.astype(np.int64) * NCELL + b, minlength=NCELL * NCELL).reshape(NCELL, NCELL).astype(float)


def slow_eig(C, kk):
    """Second eigenvalue of the reversible grid matrix restricted to cells kk."""
    kk = kk.copy()
    while True:                                            # drop cells with no counts inside the kept set
        S = C[np.ix_(kk, kk)]; ok = (S.sum(1) + S.sum(0)) > 0
        if ok.all():
            break
        kk[np.flatnonzero(kk)[~ok]] = False
    w = np.sort(np.real(np.linalg.eigvals(rev_T(C[np.ix_(kk, kk)]))))[::-1]
    return float(w[1])


def t_from_lam(lam, lag_frames=1):
    return float(-lag_frames * FRAME / np.log(lam)) if 0 < lam < 1 else float("nan")


def t_from_mu(mu, g):
    """Timescale from an eigenvalue of the geometric-horizon operator with discount g."""
    return t_from_lam(mu / ((1 - g) + g * mu))
