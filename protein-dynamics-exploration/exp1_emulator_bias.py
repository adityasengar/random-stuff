"""Exp 1 (idea C): does a learned emulator relax too fast, and how does that depend on lag and data?

Trains a small conditional generative model p(x_{t+lag}|x_t) on 'MD' pairs, then compares the
slowest implied timescale of the emulator with MD's at the same lag and discretisation.
Also measures 'leakage': probability of leaving the deep left well in one step, emulator vs MD.
"""
import json
import numpy as np
import torch
from common import (assign, count_matrix, rev_T, timescales, train_mdn, emu_step, FRAME, NX, NY)

torch.set_num_threads(4)
ref = np.load("ref.npy")
n = NX * NY
rng = np.random.default_rng(0)
rows = []
for lagf in (1, 10, 100):
    X = ref[:-lagf].reshape(-1, 2); Y = ref[lagf:].reshape(-1, 2)
    ev = rng.choice(len(X), 1_000_000, replace=False)      # evaluation starts (equilibrium)
    xe, ye = X[ev], Y[ev]
    a = assign(xe)
    C_md = count_matrix(a, assign(ye), n)
    keep = C_md.sum(1) > 0
    t_md = timescales(rev_T(C_md[np.ix_(keep, keep)]), lagf * FRAME)
    deep = xe[:, 0] < -0.7                                   # starts deep in left well
    leak_md = (ye[deep, 0] > 0.7).mean()                     # ended in the right well
    for M in (3_000, 30_000, 300_000):
        for seed in (0, 1):
            tr = np.random.default_rng(100 + seed).choice(len(X), M, replace=False)
            m = train_mdn(X[tr], Y[tr], epochs=30 if M > 3000 else 500, seed=seed)
            y_em = emu_step(m, xe)
            C = count_matrix(a, assign(y_em), n)
            t_em = timescales(rev_T(C[np.ix_(keep, keep)]), lagf * FRAME)
            leak_em = (y_em[deep, 0] > 0.7).mean()
            r = dict(lag=lagf * FRAME, M=M, seed=seed, t1_md=float(t_md[0]), t1_emu=float(t_em[0]),
                     ratio=float(t_em[0] / t_md[0]), t2_md=float(t_md[1]), t2_emu=float(t_em[1]),
                     leak_md=float(leak_md), leak_emu=float(leak_em))
            rows.append(r)
            print(r, flush=True)
            if M == 30_000 and seed == 0:
                torch.save(m.state_dict(), f"emu_lag{lagf}.pt")
json.dump(rows, open("exp1_results.json", "w"), indent=1)
