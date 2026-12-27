"""Internal-coordinate features for the 10 heavy atoms of alanine dipeptide.

9 bond lengths, 8 bond angles, 7 torsions (24 degrees of freedom). Bonds and angles are standardised;
each torsion enters as (cos, sin). Feature vector: 9 + 8 + 14 = 31 numbers. phi and psi are torsions 1, 2.
Heavy-atom order: 0 CH3  1 C  2 O | 3 N  4 CA  5 CB  6 C  7 O | 8 N  9 CH3.
"""
import numpy as np
from ala_common import dihedral

BONDS = [(1, 0), (3, 1), (4, 3), (6, 4), (8, 6), (9, 8), (2, 1), (5, 4), (7, 6)]
ANGLES = [(3, 1, 0), (4, 3, 1), (6, 4, 3), (8, 6, 4), (9, 8, 6), (2, 1, 3), (5, 4, 3), (7, 6, 4)]
TORS = [(4, 3, 1, 0), (1, 3, 4, 6), (3, 4, 6, 8), (9, 8, 6, 4),        # omega1, phi, psi, omega2
        (2, 1, 0, 3), (5, 4, 3, 6), (7, 6, 4, 8)]                      # carbonyl O, CB, carbonyl O (out-of-plane)
NB, NA, NT = len(BONDS), len(ANGLES), len(TORS)
DIM = NB + NA + 2 * NT
# means and standard deviations of bonds (nm) and angles (rad), from a 300 K run; fixed so all models share them
STATS = None


def raw(x):
    x = np.asarray(x, np.float64)
    b = np.stack([np.linalg.norm(x[..., i, :] - x[..., j, :], axis=-1) for i, j in BONDS], -1)
    a = []
    for i, j, k in ANGLES:
        u, v = x[..., i, :] - x[..., j, :], x[..., k, :] - x[..., j, :]
        a.append(np.arccos(np.clip((u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)), -1, 1)))
    t = np.stack([dihedral(x, idx) for idx in TORS], -1)
    return b, np.stack(a, -1), t


def load_stats():
    global STATS
    if STATS is None:
        STATS = np.load(__file__.replace("feats.py", "feat_stats.npy"))
    return STATS


def featurize(x):
    """(..., 10, 3) heavy atoms -> (..., 31) float32."""
    b, a, t = raw(x); s = load_stats()
    ba = (np.concatenate([b, a], -1) - s[0]) / s[1]
    return np.concatenate([ba, np.cos(t), np.sin(t)], -1).astype(np.float32)


def feat_phipsi(f):
    """phi, psi (radians) from feature vectors (numpy)."""
    c, s = f[..., NB + NA:NB + NA + NT], f[..., NB + NA + NT:]
    return np.stack([np.arctan2(s[..., 1], c[..., 1]), np.arctan2(s[..., 2], c[..., 2])], -1)


if __name__ == "__main__":
    x = np.load("data/pilot_obc_300.npy")[:, 50:]
    b, a, t = raw(x); ba = np.concatenate([b, a], -1).reshape(-1, NB + NA)
    np.save("feat_stats.npy", np.stack([ba.mean(0), ba.std(0)]))
    print("bond means", ba.mean(0)[:NB].round(4)); print("bond stds", ba.std(0)[:NB].round(4))
    print("angle means (deg)", np.degrees(ba.mean(0)[NB:]).round(1)); print("angle stds (deg)", np.degrees(ba.std(0)[NB:]).round(1))
    td = np.degrees(t).reshape(-1, NT)
    print("torsion circular means (deg)", np.degrees(np.arctan2(np.sin(t).reshape(-1, NT).mean(0), np.cos(t).reshape(-1, NT).mean(0))).round(0))
    print("torsion resultant length", np.hypot(np.sin(t).reshape(-1, NT).mean(0), np.cos(t).reshape(-1, NT).mean(0)).round(3))
    f = featurize(x); print(f.shape, np.abs(feat_phipsi(f) - np.stack([t[..., 1], t[..., 2]], -1)).max())
