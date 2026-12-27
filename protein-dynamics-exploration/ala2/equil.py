"""Equilibrium starting configurations for alanine dipeptide.

1. Short run at 700 K to find conformations with phi > 0 (rare at 300 K).
2. 512 walkers at 300 K, half started with phi < 0 and half with phi > 0, 1 ns each.
3. Markov model on the torsion grid at lag 10 ps gives the stationary weights; frames are resampled
   with weight pi(cell) / count(cell) into an equilibrium pool (full 22-atom coordinates).
"""
import pickle, sys, time, numpy as np
from ala_common import phipsi, assign, counts, its, NBIN
from ff import HEAVY
from nbsim import Sim

p, pos = pickle.load(open("params_obc.pkl", "rb"))
W, NS = 512, int(sys.argv[1]) if len(sys.argv) > 1 else 1000
t0 = time.time()
hot = Sim(p, np.repeat(pos[None], 256, 0), seed=11, temp=700.0)
xs = np.concatenate([hot.advance(1, 2500).astype(np.float64)[:, 0] for _ in range(12)])          # every 5 ps, 60 ps
ph = phipsi(xs[:, HEAVY])[:, 0]
pos_pool, neg_pool = xs[ph > 0], xs[ph < 0]
print("hot run: phi>0 fraction", (ph > 0).mean(), "pool sizes", len(pos_pool), len(neg_pool), round(time.time() - t0), flush=True)
rs = np.random.default_rng(3)
x0 = np.concatenate([neg_pool[rs.integers(len(neg_pool), size=W // 2)], pos_pool[rs.integers(len(pos_pool), size=W // 2)]])
s = Sim(p, x0, seed=12, temp=300.0); s.advance(1, 10000)                                         # 20 ps cooling, discarded
full, tor = [], []
for c in range(NS // 10):
    f = s.advance(10, 500); full.append(f); tor.append(phipsi(f[:, :, HEAVY]))
    if c % 10 == 9: print(c + 1, "x 10 ps", round(time.time() - t0), flush=True)
full, tor = np.concatenate(full, 1), np.concatenate(tor, 1)                                      # (W, NS, 22, 3)
a = assign(tor)
C = counts(a[:, :-10], a[:, 10:])
kk = (C.sum(1) + C.sum(0)) > 0; S = C[np.ix_(kk, kk)]; S = S + S.T; T = S / S.sum(1, keepdims=True)
pi_k = S.sum(1) / S.sum()                                   # stationary weights of the symmetrised model
pi = np.zeros(NBIN * NBIN); pi[kk] = pi_k
cnt = np.bincount(a.ravel(), minlength=NBIN * NBIN)
print("timescales at lag 10 ps (ps):", its(C, 10))
# symmetrised counts from non-equilibrium starts are biased; use the non-reversible stationary vector instead
Tn = C[np.ix_(kk, kk)]; Tn = Tn / Tn.sum(1, keepdims=True)
w, v = np.linalg.eig(Tn.T); st = np.real(v[:, np.argmax(np.real(w))]); st = st / st.sum()
pi2 = np.zeros(NBIN * NBIN); pi2[kk] = st
phi_cell = (np.arange(NBIN * NBIN) // NBIN + 0.5) / NBIN * 360 - 180
print("P(phi>0): symmetrised", pi[phi_cell > 0].sum(), " non-reversible", pi2[phi_cell > 0].sum(), " raw frames", (tor[..., 0] > 0).mean())
wts = (pi2[a] / np.maximum(cnt[a], 1)).ravel(); wts /= wts.sum()
idx = rs.choice(len(wts), size=20000, p=wts)
pool = full.reshape(-1, 22, 3)[idx].astype(np.float64)
np.save("data/eq_pool.npy", pool)
print("pool P(phi>0):", (phipsi(pool[:, HEAVY])[:, 0] > 0).mean(), "done", round(time.time() - t0))
