"""Generate the reference 'MD' data set and report ground-truth timescales."""
import time
import numpy as np
from common import simulate, assign, count_matrix, rev_T, timescales, FRAME, NX, NY, TAG

t = time.time()
burn = simulate(2000, 500, seed=1)[-1]            # 50 time units of burn-in
traj = simulate(2000, 6000, seed=2, x0=burn)      # 600 time units x 2000 walkers
np.save(f"ref{TAG}.npy", traj)
print("sim seconds", round(time.time() - t), traj.shape)
d = assign(traj)
for lagf in (1, 10, 50, 100):
    C = count_matrix(d[:-lagf], d[lagf:], NX * NY)
    keep = C.sum(1) > 0
    T = rev_T(C[np.ix_(keep, keep)])
    print("lag", lagf * FRAME, "timescales", np.round(timescales(T, lagf * FRAME), 2), "states", keep.sum())
