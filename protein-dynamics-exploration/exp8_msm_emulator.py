"""Exp 8: a MarS-FM-style "MSM emulator" in the toy (after Kapusniak et al., arXiv 2509.24779).

Training pairs are resampled through a coarse Markov state model built from the training data:
   source state uniform -> source frame uniform in that state -> destination state ~ T[i, :]
   -> target frame uniform in the destination state.
No state information is given at inference. Question: does the emulator's slowest timescale
match MD, and how does it compare with the coarse MSM it was trained from?

Reported ratios (1.0 = MD):
   fine_msm     classical fine-grid MSM from the same training pairs
   coarse_msm   the coarse MSM used to build the training targets (ceiling for this approach)
   emulator     mixture-density emulator trained on the resampled pairs, single step and rollout
"""
import json
import numpy as np
import torch
from common import assign, count_matrix, rev_T, timescales, train_mdn, emu_step, FRAME, NX, NY

torch.set_num_threads(4)
LAGF, M = 10, 30_000
lag = LAGF * FRAME
ref = np.load("ref.npy")
X = ref[:-LAGF].reshape(-1, 2); Y = ref[LAGF:].reshape(-1, 2)
n = NX * NY
ev = np.random.default_rng(0).choice(len(X), 1_000_000, replace=False)
xe, ye = X[ev], Y[ev]; a = assign(xe)
C_md = count_matrix(a, assign(ye), n); keep = C_md.sum(1) > 20
t_md = timescales(rev_T(C_md[np.ix_(keep, keep)]), lag)[0]


def grid_ratio(step_fn, rollout=False):
    if not rollout:
        C = count_matrix(a, assign(np.clip(np.nan_to_num(step_fn(xe)), -3, 3)), n)
    else:
        w = xe[:2000].copy(); C = np.zeros((n, n))
        for _ in range(1500):
            w2 = np.clip(np.nan_to_num(step_fn(w)), -3, 3); C += count_matrix(assign(w), assign(w2), n); w = w2
    return float(timescales(rev_T(C[np.ix_(keep, keep)]), lag)[0] / t_md)


def kmeans(x, k, rng, iters=50):
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        lab = ((x[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (lab == j).any():
                c[j] = x[lab == j].mean(0)
    return c


def wells(p):                                  # 3 metastable wells: left, right, top
    return np.where(p[:, 1] > 1.0, 2, np.where(p[:, 0] < 0, 0, 1))


rows = []
for seed in range(4):
    rng = np.random.default_rng(100 + seed)
    tr = rng.choice(len(X), M, replace=False); xt, yt = X[tr], Y[tr]
    Cg = count_matrix(assign(xt), assign(yt), n); kg = Cg.sum(1) >= 5
    row = dict(seed=seed, fine_msm=float(timescales(rev_T(Cg[np.ix_(kg, kg)]), lag)[0] / t_md))
    cents = kmeans(xt, 10, rng)
    schemes = {"3 wells": (wells, 3),
               "10 k-means": (lambda p: ((p[:, None, :] - cents[None]) ** 2).sum(-1).argmin(1), 10)}
    for name, (lab, k) in schemes.items():
        si, sj = lab(xt), lab(yt)
        T = rev_T(count_matrix(si, sj, k))
        coarse = float(timescales(T, lag, k=1)[0] / t_md)
        frames = np.concatenate([xt, yt]); fl = np.concatenate([si, sj])
        members = [np.flatnonzero(fl == j) for j in range(k)]
        N = 120_000
        src = rng.integers(0, k, N)                                    # uniform over source states
        dst = np.array([rng.choice(k, p=T[i]) for i in src])
        x0 = frames[[members[i][rng.integers(len(members[i]))] for i in src]]
        x1 = frames[[members[j][rng.integers(len(members[j]))] for j in dst]]
        m = train_mdn(x0, x1, epochs=25, seed=seed)
        fn = lambda z, m=m: emu_step(m, z)
        one, roll = grid_ratio(fn), grid_ratio(fn, rollout=True)
        row[name] = dict(coarse_msm=coarse, emulator_one_step=one, emulator_rollout=roll)
        print(f"seed {seed}  fine_msm={row['fine_msm']:.2f}  {name:10s} coarse_msm={coarse:.2f}  "
              f"emulator one-step={one:.2f} rollout={roll:.2f}", flush=True)
    rows.append(row)
json.dump(dict(t_md=float(t_md), rows=rows), open("exp8_results.json", "w"), indent=1)
