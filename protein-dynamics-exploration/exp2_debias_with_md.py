"""Exp 2 (idea A): given a biased emulator and a small MD budget, how well can we estimate the
slowest timescale? Budget B = number of short MD bursts (each one lag long).

Estimators
  md_only        equilibrium starts, MD counts only
  emu_only       emulator, no MD
  shrink         MD counts + emulator pseudo-counts (Bayesian prior, kappa = prior weight / B)
  ppi            control variate: emulator flows + mean(MD one-hot - emulator prob) on the B starts
  alloc_emu      MD bursts placed where the emulator says they reduce eigenvalue variance most
  alloc_oracle   same, using the true transition matrix to place bursts (upper bound)
  alloc_eq       row estimator with equilibrium allocation (fair baseline for alloc_*)
"""
import json
import os
import numpy as np
import torch
from common import MDN, assign, count_matrix, rev_T, timescales, emu_step, train_mdn, FRAME, NX, NY, TAG

LAGF = 10
lag = LAGF * FRAME
ref = np.load(f"ref{TAG}.npy")
X = ref[:-LAGF].reshape(-1, 2); Y = ref[LAGF:].reshape(-1, 2)
n_all = NX * NY
a_all, b_all = assign(X), assign(Y)
cnt = np.bincount(a_all, minlength=n_all)
keep = np.flatnonzero(cnt > 200)              # drop only cells visited < 200 times in 12M frames
remap = -np.ones(n_all, int); remap[keep] = np.arange(len(keep)); n = len(keep)
ok = remap[a_all] >= 0
X, Y, a_all, b_all = X[ok], Y[ok], remap[a_all[ok]], remap[b_all[ok]]
b_all = np.where(b_all < 0, a_all, b_all)     # jumps into dropped cells count as staying put
C_true = count_matrix(a_all, b_all, n)
T_true = rev_T(C_true); t_true = timescales(T_true, lag)[0]

rng = np.random.default_rng(0)
if not os.path.exists(f"emu_lag{LAGF}{TAG}.pt"):          # train the emulator if Exp 1 did not
    tr = np.random.default_rng(100).choice(len(X), 30_000, replace=False)
    torch.save(train_mdn(X[tr], Y[tr], seed=0).state_dict(), f"emu_lag{LAGF}{TAG}.pt")
m = MDN(); m.load_state_dict(torch.load(f"emu_lag{LAGF}{TAG}.pt"))
# emulator pool: 300k equilibrium starts, S samples each -> emulator probabilities per start
POOL, S = 300_000, 20
pool = rng.choice(len(X), POOL, replace=False)
pa, pb = a_all[pool], b_all[pool]
em = np.stack([remap[assign(emu_step(m, X[pool]))] for _ in range(S)], 1)   # (POOL, S)
em = np.where(em < 0, pa[:, None], em)        # rare jumps outside visited grid: stay put
F_emu = count_matrix(np.repeat(pa, S), em.ravel(), n) / (POOL * S)          # joint flows
T_emu = rev_T(F_emu); t_emu = timescales(T_emu, lag)[0]
print(f"true t1={t_true:.1f}  emulator t1={t_emu:.1f}  ratio={t_emu / t_true:.2f}", flush=True)


def t1_rev(F):
    F = np.clip(F + F.T, 0, None) + 1e-12 * np.eye(n)
    return timescales(F / F.sum(1, keepdims=True), lag)[0]


def t1_rows(T):
    w = np.sort(np.real(np.linalg.eigvals(T)))[::-1]
    return -lag / np.log(np.clip(w[1], 1e-9, 1 - 1e-9))


def alloc_weights(T):
    """Optimal burst allocation n_i ~ sqrt(q_i), q_i = variance of eigenvalue sensitivity in row i."""
    w, R = np.linalg.eig(T); o = np.argsort(-np.real(w)); r = np.real(R[:, o[1]])
    wl, L = np.linalg.eig(T.T); ol = np.argsort(-np.real(wl)); l = np.real(L[:, ol[1]])
    s = np.outer(l, r) / (l @ r)
    q = (T * s**2).sum(1) - (T * s).sum(1) ** 2
    q = np.sqrt(np.clip(q, 0, None))
    return 0.9 * q / q.sum() + 0.1 / n


by_state = [np.flatnonzero(a_all == i) for i in range(n)]
T_emu_rows = F_emu / F_emu.sum(1, keepdims=True)
T_true_rows = C_true / C_true.sum(1, keepdims=True)
pi_eq = C_true.sum(1) / C_true.sum()
W = dict(alloc_emu=alloc_weights(T_emu_rows), alloc_oracle=alloc_weights(T_true_rows), alloc_eq=pi_eq)


def row_estimate(weights, B, rng):
    ni = rng.multinomial(B, weights)
    C = T_emu_rows.copy()                      # weak prior: one emulator pseudo-count per row
    for i in np.flatnonzero(ni):
        idx = by_state[i][rng.integers(0, len(by_state[i]), ni[i])]
        np.add.at(C[i], b_all[idx], 1.0)
    return t1_rows(C / C.sum(1, keepdims=True))


res = {}
for B in (1_000, 5_000, 25_000):
    est = {k: [] for k in ("md_only", "shrink_0.2", "shrink_1", "ppi", "alloc_eq", "alloc_emu", "alloc_oracle")}
    for trial in range(60):
        r = np.random.default_rng(1000 + trial)
        idx = r.integers(0, POOL, B)
        C_md = count_matrix(pa[idx], pb[idx], n)
        est["md_only"].append(t1_rev(C_md))
        for kappa in (0.2, 1):
            est[f"shrink_{kappa}"].append(t1_rev(C_md + kappa * B * F_emu))
        C_em_same = count_matrix(np.repeat(pa[idx], S), em[idx].ravel(), n) / S
        est["ppi"].append(t1_rev(F_emu + (C_md - C_em_same) / B))
        for k in ("alloc_eq", "alloc_emu", "alloc_oracle"):
            est[k].append(row_estimate(W[k], B, r))
    res[B] = {}
    print(f"\nMD budget B={B} bursts  (= {B * lag:.0f} time units = {B * lag / t_true:.0f} relaxation times)")
    print(f"  {'emu_only':13s} bias={t_emu / t_true - 1:+.2f}  std=0.00  rmse={abs(t_emu / t_true - 1):.2f}")
    for k, v in est.items():
        v = np.array(v) / t_true
        res[B][k] = dict(bias=float(v.mean() - 1), std=float(v.std()), rmse=float(np.sqrt(((v - 1) ** 2).mean())))
        print(f"  {k:13s} bias={v.mean() - 1:+.2f}  std={v.std():.2f}  rmse={res[B][k]['rmse']:.2f}", flush=True)
json.dump(dict(t_true=float(t_true), t_emu=float(t_emu), results=res), open(f"exp2_results{TAG}.json", "w"), indent=1)
np.savez(f"msm_mats{TAG}.npz", T_true=T_true, T_emu=T_emu, keep=keep)
