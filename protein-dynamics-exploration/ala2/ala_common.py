"""Shared helpers for the alanine dipeptide experiments: torsions from heavy atoms, torsion-grid
Markov model read-out, local-frame coordinates."""
import numpy as np

FRAME_PS = 1.0                      # saved frame spacing in ps (500 steps of 2 fs)
NBIN = 18                           # 20-degree bins on each torsion -> 324 cells
PHI_H, PSI_H = (1, 3, 4, 6), (3, 4, 6, 8)      # indices into the 10 saved heavy atoms


def dihedral(x, idx):
    p0, p1, p2, p3 = (x[..., i, :].astype(np.float64) for i in idx)
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 /= np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
    return np.arctan2((np.cross(b1, v) * w).sum(-1), (v * w).sum(-1))


def phipsi(x):
    """x: (..., 10, 3) heavy atoms -> (..., 2) radians."""
    return np.stack([dihedral(x, PHI_H), dihedral(x, PSI_H)], -1)


def assign(tor, nbin=NBIN):
    b = np.floor((tor + np.pi) / (2 * np.pi) * nbin).astype(np.int64) % nbin
    return b[..., 0] * nbin + b[..., 1]


def counts(a, b, n=NBIN * NBIN):
    return np.bincount(a.ravel() * n + b.ravel(), minlength=n * n).reshape(n, n).astype(np.float64)


def eigs(C, k=3):
    """Leading eigenvalues (after 1) of the reversible grid model on the connected visited cells."""
    kk = (C.sum(1) + C.sum(0)) > 0
    while True:
        S = C[np.ix_(kk, kk)]; ok = (S.sum(1) + S.sum(0)) > 0
        if ok.all():
            break
        kk[np.flatnonzero(kk)[~ok]] = False
    S = C[np.ix_(kk, kk)]; S = S + S.T
    w = np.sort(np.real(np.linalg.eigvals(S / S.sum(1, keepdims=True))))[::-1]
    return w[1:k + 1]


def its(C, lag_frames, k=3):
    w = np.clip(eigs(C, k), 1e-12, 1 - 1e-12)
    return -lag_frames * FRAME_PS / np.log(w)


def its_rows(C, lag, k=2):
    """Timescales (ps) from the row-normalised grid matrix. Cells without a row are dropped, and so is every
    closed set of cells other than the main one: a single generated frame that stays in a rarely visited
    cell would otherwise form a closed set and put a spurious eigenvalue at 1."""
    from scipy.sparse.csgraph import connected_components
    kk = C.sum(1) > 0
    while True:
        S = C[np.ix_(kk, kk)]; ok = S.sum(1) > 0
        if not ok.all():
            kk[np.flatnonzero(kk)[~ok]] = False
            continue
        n, lab = connected_components(S > 0, connection="strong")
        closed = [i for i in range(n) if S[np.ix_(lab == i, lab != i)].sum() == 0]
        if len(closed) <= 1:
            break
        main = max(closed, key=lambda i: S[lab == i].sum())
        kk[np.flatnonzero(kk)[np.isin(lab, [i for i in closed if i != main])]] = False
    w = np.sort(np.real(np.linalg.eigvals(S / S.sum(1, keepdims=True))))[::-1][1:k + 1]
    return [float(-lag / np.log(x)) if 0 < x < 1 else float("nan") for x in w]
