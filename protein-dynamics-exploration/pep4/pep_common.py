"""Shared code for the tetrapeptide experiments (Exp 18): torsion units, states and lagged counts.

A "unit" is one torsion of one residue in one peptide (for example phi of the Leu at position 2 of
FLRH). Its states are basins of that torsion, defined once per (residue type, torsion) from the
pooled histogram of the training peptides, so the same states apply to every peptide. A unit is a
small Markov chain; its transitions i -> j are the events whose rates are compared across peptides.
"""
import csv
import glob
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
NBINS = 72                                   # 5-degree bins
# torsions that shift by 180 degrees when two equivalent atoms swap labels: analysed at doubled angle
SYMMETRIC = {("PHE", "chi2"), ("TYR", "chi2"), ("ASP", "chi2"), ("GLU", "chi3")}


def split(name):
    return [r["name"] for r in csv.DictReader(open(os.path.join(HERE, name)))]


def have(names):
    return [n for n in names if os.path.exists(f"{DATA}/{n}.npz")]


def load(name):
    """Angles in radians (frames x torsions, frames 1 ps apart) and one (position, residue, torsion) per column."""
    z = np.load(f"{DATA}/{name}.npz")
    labs = [(int(p), r, t) for p, r, t in (l.split(":") for l in z["labels"])]
    ang = z["ang"].astype(np.float32)
    for j, (p, r, t) in enumerate(labs):
        if (r, t) in SYMMETRIC:
            ang[:, j] = np.angle(np.exp(2j * ang[:, j]))
    return ang, labs


def histogram(x):
    return np.histogram(x, NBINS, (-np.pi, np.pi))[0].astype(float)


def find_states(h, min_depth=2.0, sigma=1.5):
    """Basins of a circular histogram. A basin is kept if the lower of its two barriers is at least min_depth kT above
    its minimum. Returns the bin index of each boundary (sorted; empty for a single basin) and the smoothed -log p."""
    k = np.arange(-6, 7); w = np.exp(-0.5 * (k / sigma) ** 2); w /= w.sum()
    p = sum(wi * np.roll(h, ki) for wi, ki in zip(w, k)); p = p / p.sum(); F = -np.log(np.maximum(p, 1e-9))
    mins = [i for i in range(NBINS) if F[i] < F[i - 1] and F[i] <= F[(i + 1) % NBINS]]

    def barrier(a, b):                       # highest point going up from bin a to bin b around the circle
        idx = [(a + s) % NBINS for s in range(1, (b - a) % NBINS)] if a != b else [(a + s) % NBINS for s in range(1, NBINS)]
        j = idx[int(np.argmax(F[idx]))] if idx else a
        return j, F[j]
    while len(mins) > 1:
        depth = [min(barrier(mins[i - 1], m)[1], barrier(m, mins[(i + 1) % len(mins)])[1]) - F[m] for i, m in enumerate(mins)]
        i = int(np.argmin(depth))
        if depth[i] >= min_depth:
            break
        mins.pop(i)
    if len(mins) < 2:
        return [], F
    return sorted(barrier(m, mins[(i + 1) % len(mins)])[0] for i, m in enumerate(mins)), F


def state_of(x, bounds):
    """State index of each angle: 0 for a single basin; otherwise the interval between consecutive boundaries (circular)."""
    if not bounds:
        return np.zeros(len(x), np.int8)
    b = np.clip(((x + np.pi) / (2 * np.pi) * NBINS).astype(int), 0, NBINS - 1)
    return (np.searchsorted(np.array(bounds), b, side="right") % len(bounds)).astype(np.int8)


def fit_states(names, min_depth=2.0):
    """Pooled histogram and state boundaries for every (residue type, torsion) seen in the given peptides."""
    H = {}
    for n in names:
        ang, labs = load(n)
        for j, (p, r, t) in enumerate(labs):
            H[(r, t)] = H.get((r, t), 0) + histogram(ang[:, j])
    out = {}
    for key, h in H.items():
        bounds, F = find_states(h, min_depth)
        b = np.arange(NBINS); s = state_of(-np.pi + (b + 0.5) * 2 * np.pi / NBINS, bounds)
        pop = np.array([h[s == i].sum() for i in range(max(1, len(bounds)))]) / h.sum()
        centre = [float(np.degrees(-np.pi + (b[s == i][np.argmin(F[s == i])] + 0.5) * 2 * np.pi / NBINS)) for i in range(max(1, len(bounds)))]
        out[key] = {"bounds": bounds, "pop": pop, "centre": centre}
    return out


def units(name, states):
    """All units of a peptide that have at least two states: dicts with the discrete trajectory and covariates."""
    ang, labs = load(name)
    res = {p: r for p, r, t in labs}
    for p in range(1, 5):                    # residues without any listed torsion (none expected) fall back to the sequence
        res.setdefault(p, None)
    out = []
    for j, (p, r, t) in enumerate(labs):
        st = states.get((r, t))
        if st is None or len(st["bounds"]) < 2:
            continue
        out.append({"pep": name, "pos": p, "res": r, "tor": t, "left": name[p - 2] if p > 1 else "-", "right": name[p] if p < 4 else "-",
                    "k": len(st["bounds"]), "d": state_of(ang[:, j], st["bounds"])})
    return out


def counts(d, k, lag, start=0, stop=None):
    """Transition counts of the chain sampled every `lag` frames between frames start and stop."""
    x = d[start:stop:lag].astype(np.int64)
    return np.bincount(x[:-1] * k + x[1:], minlength=k * k).reshape(k, k).astype(float)


def slow_time(T, lag_ps):
    """Slowest relaxation time (ps) of a row-stochastic matrix restricted to rows that have counts; nan if undefined."""
    ok = np.isfinite(T).all(1)
    if ok.sum() < 2:
        return np.nan
    T = T[np.ix_(ok, ok)]; T = T / T.sum(1, keepdims=True)
    w = np.sort(np.linalg.eigvals(T).real)[::-1]
    return -lag_ps / np.log(w[1]) if 0 < w[1] < 1 else np.nan


def rows(C):
    """Row-normalised transition matrix; rows without counts are nan."""
    n = C.sum(1, keepdims=True)
    return np.where(n > 0, C / np.maximum(n, 1), np.nan)
