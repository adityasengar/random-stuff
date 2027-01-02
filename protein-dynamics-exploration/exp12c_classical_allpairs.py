"""Exp 12c: classical grid MSM from ALL within-burst pairs (control added after an audit).

Exp 12 and Exp 15 built their "classical at lag n" baseline from the first and last frame of each
burst only, which throws away most of the data the learned models see. This uses every pair of
frames a fixed lag apart inside the bursts (same bursts, grid and estimator).
Values are estimate / reference.
Usage: [POT=.. TAG=.. TREF=.. TRANS=..] python exp12c_classical_allpairs.py n seed
"""
import json
import os
import sys
import numpy as np
from common import assign, count_matrix, TAG, POT
from ghm_common import n, top_eigs, ratio_lam, make_bursts, NT

N, SEED = int(sys.argv[1]), int(sys.argv[2])
bursts = make_bursts(SEED, N)
a = assign(bursts.reshape(-1, 2)).reshape(len(bursts), N + 1)
row = dict(pot=POT + TAG, n=N, seed=SEED, bursts=len(bursts))
for lag in sorted({1, 5, 10, 20, 50, N}):
    if lag > N:
        continue
    C = count_matrix(a[:, :-lag].ravel(), a[:, lag:].ravel(), n)
    kk = (C.sum(1) > 0) & (C.sum(0) > 0)
    row[f"all_pairs_lag_{lag}"] = ratio_lam(top_eigs(C, kk), lag) if kk.sum() > NT + 1 else None
C = count_matrix(a[:, 0], a[:, -1], n); kk = (C.sum(1) > 0) & (C.sum(0) > 0)
row["end_points_lag_n"] = ratio_lam(top_eigs(C, kk), N) if kk.sum() > NT + 1 else None
os.makedirs("exp12c_runs", exist_ok=True)
json.dump(row, open(f"exp12c_runs/{POT}{TAG}_n{N}_s{SEED}.json", "w"), indent=1)
print(json.dumps(row), flush=True)
