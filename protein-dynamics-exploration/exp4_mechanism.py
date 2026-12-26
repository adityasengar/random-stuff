"""Exp 4 (idea C follow-up): why is the emulator too fast, and do simple fixes work?

Three-well system, lag 1, 30k training pairs unless stated.
  A. Where does the excess barrier crossing come from? (per start region: crossing prob., step size)
  B. Variants, each scored by emulator/MD slowest-timescale ratio (one step and long rollout):
       mdn            baseline (as in Exp 1)
       mdn_long       same data, 10x more optimisation steps  (is it just under-training?)
       flow           conditional flow-matching emulator      (is it specific to the model class?)
       mdn_w0.5/w1    loss re-weighted by density^-alpha      (fix: care more about rare regions)
       mdn_uniform    same number of pairs, starts spread uniformly over space (fix: better data)
"""
import json
import numpy as np
import torch
from common import (assign, count_matrix, rev_T, timescales, train_mdn, emu_step, train_flow,
                    flow_step, FRAME, NX, NY)

torch.set_num_threads(2)
LAGF, M = 10, 30_000
lag = LAGF * FRAME
ref = np.load("ref.npy")
X = ref[:-LAGF].reshape(-1, 2); Y = ref[LAGF:].reshape(-1, 2)
n = NX * NY
rng = np.random.default_rng(0)
ev = rng.choice(len(X), 1_000_000, replace=False)
xe, ye = X[ev], Y[ev]; a = assign(xe)
C_md = count_matrix(a, assign(ye), n); keep = C_md.sum(1) > 20        # 20 of 1M starts; a higher cut removes the barrier cells
t_md = timescales(rev_T(C_md[np.ix_(keep, keep)]), lag)[0]
cell_count = np.bincount(assign(X), minlength=n)
dens = cell_count / cell_count.sum()


def score(step_fn):
    y1 = np.clip(np.nan_to_num(step_fn(xe)), -3.0, 3.0)
    C = count_matrix(a, assign(y1), n)
    one = timescales(rev_T(C[np.ix_(keep, keep)]), lag)[0] / t_md
    w = xe[:2000].copy(); da = []
    for _ in range(1500):                       # rollout: 2000 walkers x 1500 emulator steps
        w2 = np.clip(np.nan_to_num(step_fn(w)), -3.0, 3.0)   # keep diverging walkers in the box
        da.append((assign(w), assign(w2))); w = w2
    C = sum(count_matrix(p, q, n) for p, q in da)
    roll = timescales(rev_T(C[np.ix_(keep, keep)]), lag)[0] / t_md
    return float(one), float(roll), y1


def region_table(y_em):
    edges = [-2.5, -1.0, -0.6, -0.3, 0.0]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (xe[:, 0] >= lo) & (xe[:, 0] < hi) & (xe[:, 1] < 1.0)
        out.append(dict(region=f"x in [{lo},{hi})", frac_starts=float(s.mean()),
                        cross_md=float((ye[s, 0] > 0.3).mean()), cross_emu=float((y_em[s, 0] > 0.3).mean()),
                        step_md=float((ye[s] - xe[s]).std()), step_emu=float((y_em[s] - xe[s]).std())))
    return out


res = {}
for seed in (0, 1, 2):
    tr = np.random.default_rng(100 + seed).choice(len(X), M, replace=False)
    xt, yt = X[tr], Y[tr]
    w_dens = dens[assign(xt)]
    # uniform-in-space training set: pick cells uniformly among visited cells, then a frame inside
    r = np.random.default_rng(200 + seed)
    cells = np.flatnonzero(cell_count > 200)
    order = np.argsort(assign(X), kind="stable"); starts = np.concatenate([[0], np.cumsum(cell_count)])
    pick = r.choice(cells, M)
    tu = order[starts[pick] + (r.random(M) * cell_count[pick]).astype(int)]
    variants = {
        "mdn": lambda: train_mdn(xt, yt, seed=seed),
        "mdn_long": lambda: train_mdn(xt, yt, epochs=300, seed=seed),
        "flow": lambda: train_flow(xt, yt, seed=seed),
        "mdn_w0.5": lambda: train_mdn(xt, yt, epochs=300, seed=seed, w=w_dens ** -0.5),
        "mdn_w1": lambda: train_mdn(xt, yt, epochs=300, seed=seed, w=w_dens ** -1.0),
        "mdn_uniform": lambda: train_mdn(X[tu], Y[tu], epochs=300, seed=seed),
    }
    for name, make in variants.items():
        m = make()
        fn = (lambda z, m=m: flow_step(m, z)) if name == "flow" else (lambda z, m=m: emu_step(m, z))
        one, roll, y1 = score(fn)
        res.setdefault(name, []).append(dict(seed=seed, one_step=one, rollout=roll))
        print(f"seed {seed} {name:12s} one-step ratio={one:.2f}  rollout ratio={roll:.2f}", flush=True)
        if seed == 0 and name in ("mdn", "mdn_long"):
            res[f"regions_{name}"] = region_table(y1)
            for row in res[f"regions_{name}"]:
                print("   ", row, flush=True)
json.dump(dict(t_md=float(t_md), results=res), open("exp4_results.json", "w"), indent=1)
