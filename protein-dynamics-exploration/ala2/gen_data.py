"""Simulate alanine dipeptide (implicit solvent, 300 K) from stratified starts.

  python gen_data.py NAME SEED W_POS W_NEG T_PS

W_POS walkers start with phi > 0 (the rare left-handed region) and W_NEG with phi < 0, drawn from
data/eq_pool.npy. 20 ps are discarded, then T_PS frames at 1 ps are saved as heavy-atom coordinates:
data/NAME.npy with shape (walkers, T_PS + 1, 10, 3), float32.
Starting half the walkers in the rare region makes its exits well sampled; all analyses use
row-normalised transition matrices, which do not need equilibrium starts.

RESAMPLE=1 redraws all velocities from the Maxwell-Boltzmann distribution before every saved frame.
That is the ideal one-step emulator: exact samples of x(t + 1 ps) given x(t) alone, chained.
"""
import os, pickle, sys, time, numpy as np
from ala_common import phipsi
from ff import HEAVY
from nbsim import Sim

name, seed, wp, wn, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
p, _ = pickle.load(open("params_obc.pkl", "rb"))
pool = np.load("data/eq_pool.npy"); ph = phipsi(pool[:, HEAVY])[:, 0]
rs = np.random.default_rng(1000 + seed)
pos, neg = np.flatnonzero(ph > 0), np.flatnonzero(ph < 0)
x0 = np.concatenate([pool[rs.choice(pos, wp)], pool[rs.choice(neg, wn)]])
s = Sim(p, x0, seed=5000 + seed, out_idx=HEAVY)
t0 = time.time(); s.advance(1, 10000)
out = np.empty((wp + wn, T + 1, 10, 3), np.float32); out[:, 0] = s.X[:, HEAVY]
RESAMPLE = int(os.environ.get("RESAMPLE", 0))          # 1: redraw all velocities before every saved frame
for c in range(0, T, 50):
    n = min(50, T - c)
    if RESAMPLE:
        for k in range(n):
            s.V = rs.standard_normal(s.X.shape) * np.sqrt(s.kt / s.mass)[None, :, None]
            out[:, 1 + c + k:2 + c + k] = s.advance(1, 500)
    else:
        out[:, 1 + c:1 + c + n] = s.advance(n, 500)
    print(c + n, "ps", round(time.time() - t0), flush=True)
np.save(f"data/{name}.npy", out)
