"""Exp 10b: same short-lag setting as Exp 10, but the state network is trained with a variational
(VAMP-2) score instead of the likelihood of the transition density.

   chi(x)  soft membership in K states (same network as Exp 10)
   trained to maximise the reversible VAMP-2 score summed over lags 0.1, 0.2, 0.5
   kinetics: Koopman matrix  K_tau = C0^-1 C_tau  on the learned states, from all training pairs;
             rate matrix Q = logm(K_tau) / tau, so timescale = -tau / ln(eigenvalue)

Reported: slowest timescale / 92.0 at each training lag, per K. Three-well system.
Usage: python exp10b_variational_layer.py [pairs_per_lag] [n_seeds]
"""
import json
import sys
import numpy as np
import torch
import torch.nn as nn
from common import FRAME

torch.set_num_threads(4)
NPER = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 3
TRAIN_LAGF = (1, 2, 5)
T_REF = 92.0
ref = np.load("ref.npy")


def covs(cx, cy):
    n = len(cx)
    C0 = (cx.T @ cx + cy.T @ cy) / (2 * n)
    Ct = (cx.T @ cy + cy.T @ cx) / (2 * n)
    return C0, Ct


def whitened(C0, Ct, eps=1e-6):
    w, V = torch.linalg.eigh(C0 + eps * torch.eye(len(C0), dtype=C0.dtype))
    W = V @ torch.diag(w.clamp_min(eps) ** -0.5) @ V.T
    return W @ Ct @ W


def train(data, K, seed, steps=6000, bs=4096, lr=2e-3):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, K))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        loss = 0.0
        for x, y, _ in data:
            i = torch.randint(0, len(x), (bs,))
            M = whitened(*covs(torch.softmax(net(x[i]), -1).double(), torch.softmax(net(y[i]), -1).double()))
            loss = loss - (M ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


rows = []
for seed in range(NSEED):
    rng = np.random.default_rng(100 + seed)          # same training pairs as Exp 10
    data = []
    for lf in TRAIN_LAGF:
        X = ref[:-lf].reshape(-1, 2); Y = ref[lf:].reshape(-1, 2)
        idx = rng.choice(len(X), NPER, replace=False)
        data.append((torch.as_tensor(X[idx]), torch.as_tensor(Y[idx]), lf * FRAME))
    row = dict(seed=seed)
    for K in (3, 6, 12):
        net = train(data, K, seed)
        with torch.no_grad():
            for x, y, tau in data:
                M = whitened(*covs(torch.softmax(net(x), -1).double(), torch.softmax(net(y), -1).double()))
                lam = torch.linalg.eigvalsh(M).flip(0)[1:3].clamp(1e-9, 1 - 1e-9).numpy()
                row[f"variational_K{K}_lag{tau:g}"] = float(-tau / np.log(lam[0]) / T_REF)
                row[f"variational_K{K}_lag{tau:g}_t2"] = float(-tau / np.log(lam[1]))
    rows.append(row)
    print(f"seed {seed}", flush=True)
    for k_, v in row.items():
        if k_ != "seed":
            print(f"   {k_:34s} {v:.2f}", flush=True)
    json.dump(dict(t_ref=T_REF, pairs_per_lag=NPER, rows=rows), open(f"exp10b_results_{NPER}.json", "w"), indent=1)
