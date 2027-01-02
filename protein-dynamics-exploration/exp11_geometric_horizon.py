"""Exp 11: geometric-horizon emulator trained by bootstrapping from one-step pairs.

Idea borrowed from reinforcement learning (gamma-models, Janner et al. 2020; Temporal Difference
Flows, Farebrother et al. 2025). Instead of the fixed-lag density p_tau(y|x), learn
    m_gamma(y | x) = (1 - gamma) * sum_k gamma^k p_{(k+1) tau}(y | x)
i.e. where the system is after a random, geometrically distributed number of steps. It obeys
    m_gamma(.|x) = (1 - gamma) p_tau(.|x) + gamma E_{x' ~ p_tau(.|x)} m_gamma(.|x')
so it can be trained from ONE-STEP pairs (x, x') only: with probability 1 - gamma the target is x',
otherwise a sample drawn from a slowly updated copy of the model at x'.

m_gamma has the same eigenfunctions as the transfer operator, with eigenvalues
    mu = (1 - gamma) lam / (1 - gamma lam),
so a timescale can be read from mu and mapped back to lam. For slow processes mu is much further
from 1 than lam is, which makes the read-out better conditioned.

Three-well system, one-step lag 0.1, target timescale 92 (= 920 steps).
Compared on the same lag-0.1 pairs: classical grid MSM, plain one-step emulator.
Reference with extra data: the same model trained on true geometric-horizon pairs from long trajectories.

Usage: python exp11_geometric_horizon.py [n_pairs] [n_seeds] [steps]
"""
import copy
import json
import os
import sys
import numpy as np
import torch
from common import assign, count_matrix, rev_T, MDN, FRAME, NX, NY

torch.set_num_threads(4)
M = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 3
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 20_000
T_REF, LAG = 92.0, FRAME
LONG_ONLY = os.environ.get("LONG_ONLY") == "1"      # only the gamma=0.99 bootstrapped model (for longer training)
ref = np.load("ref.npy")                      # (frames, walkers, 2), spacing 0.1
F, W, _ = ref.shape
n = NX * NY
rng0 = np.random.default_rng(0)
ev_f = rng0.integers(0, F - 1, 500_000); ev_w = rng0.integers(0, W, 500_000)
xe = ref[ev_f, ev_w]; a_e = assign(xe)
keep = np.bincount(a_e, minlength=n) > 10


def slow_eig(y):
    C = count_matrix(a_e, assign(np.clip(np.nan_to_num(y), -3, 3)), n)
    kk = keep & (C.sum(1) + C.sum(0) > 0)
    return float(np.sort(np.real(np.linalg.eigvals(rev_T(C[np.ix_(kk, kk)]))))[::-1][1])


def t_from_lam(lam):
    return -LAG / np.log(lam)


def t_from_mu(mu, g):
    return t_from_lam(mu / ((1 - g) + g * mu))


def geometric_pairs(g, size, rng, max_k=2500):
    """True geometric-horizon pairs from the long reference trajectories."""
    k = np.minimum(rng.geometric(1 - g, size) - 1, max_k)          # k >= 0 extra steps
    f = rng.integers(0, F - 1 - max_k, size); w = rng.integers(0, W, size)
    return ref[f, w], ref[f + 1 + k, w]


def sample(m, x, chunk=250_000):
    x = torch.as_tensor(x)
    return torch.cat([m.sample(x[i:i + chunk]) for i in range(0, len(x), chunk)]).numpy()


def fit(x, y, seed, g=None, bs=1024, lr=1e-3, ema=0.995):
    """g=None: plain maximum likelihood on (x, y). Otherwise bootstrapped geometric-horizon training."""
    torch.manual_seed(seed)
    m = MDN(K=12); tgt = copy.deepcopy(m)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    for _ in range(STEPS):
        i = torch.randint(0, len(x), (bs,)); target = y[i]
        if g is not None:
            boot = tgt.sample(y[i]).clamp(-3, 3)
            target = torch.where(torch.rand(bs, 1) < 1 - g, y[i], boot)
        loss = m.nll(x[i], target)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if g is not None:
            with torch.no_grad():
                for p, q in zip(tgt.parameters(), m.parameters()):
                    p.mul_(ema).add_(q, alpha=1 - ema)
    return m


# check of the read-out on true geometric-horizon data
for g in (0.9, 0.99):
    xs, ys = geometric_pairs(g, 500_000, np.random.default_rng(1))
    C = count_matrix(assign(xs), assign(ys), n); kk = C.sum(1) > 10
    mu = np.sort(np.real(np.linalg.eigvals(rev_T(C[np.ix_(kk, kk)]))))[::-1][1]
    print(f"read-out check, gamma={g}: mu={mu:.4f}  timescale/92 = {t_from_mu(mu, g) / T_REF:.2f}", flush=True)

rows = []
for seed in range(NSEED):
    rng = np.random.default_rng(100 + seed)
    f = rng.integers(0, F - 1, M); w = rng.integers(0, W, M)
    x, y = ref[f, w], ref[f + 1, w]                               # one-step pairs only
    row = dict(seed=seed)
    if not LONG_ONLY:
        C = count_matrix(assign(x), assign(y), n); kg = C.sum(1) >= 5
        lam = np.sort(np.real(np.linalg.eigvals(rev_T(C[np.ix_(kg, kg)]))))[::-1][1]
        row["classical_grid"] = float(t_from_lam(lam) / T_REF)
        m1 = fit(x, y, seed)
        row["one_step_emulator"] = float(t_from_lam(slow_eig(sample(m1, xe))) / T_REF)
    for g in ((0.99,) if LONG_ONLY else (0.9, 0.99)):
        mg = fit(x, y, seed, g=g)
        row[f"bootstrapped_gamma{g}"] = float(t_from_mu(slow_eig(sample(mg, xe)), g) / T_REF)
    if not LONG_ONLY:
        xs, ys = geometric_pairs(0.99, M, rng)                    # needs long trajectories
        mo = fit(xs, ys, seed)
        row["direct_gamma0.99_long_data"] = float(t_from_mu(slow_eig(sample(mo, xe)), 0.99) / T_REF)
    rows.append(row)
    print(f"seed {seed}: " + "  ".join(f"{k}={v:.2f}" for k, v in row.items() if k != "seed"), flush=True)
    json.dump(dict(t_ref=T_REF, n_pairs=M, steps=STEPS, rows=rows), open(f"exp11_results{'_long' if LONG_ONLY else ''}.json", "w"), indent=1)
