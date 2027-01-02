"""Pilot: all walkers start in one conformation; watch phi/psi populations relax."""
import pickle, sys, time, numpy as np
from ff import HEAVY
from nbsim import Sim
tag, temp, W, ns_ps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
p, pos = pickle.load(open(f"params_{tag}.pkl", "rb"))
s = Sim(p, np.repeat(pos[None], W, 0), seed=7, temp=temp, out_idx=HEAVY)
t = time.time(); chunks = []
for c in range(ns_ps // 50):
    chunks.append(s.advance(50, 500)); print(c, round(time.time() - t), flush=True)
    np.save(f"data/pilot_{tag}_{int(temp)}.npy", np.concatenate(chunks, 1))
    pickle.dump((s.X, s.V), open(f"data/pilot_{tag}_{int(temp)}_state.pkl", "wb"))
