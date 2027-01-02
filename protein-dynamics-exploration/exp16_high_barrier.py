"""Exp 16: does a long horizon help at a high barrier? Rerun of the Exp 12 high-barrier comparison
with the problems found in the audit removed.

Differences from Exp 12:
  - every seed and burst length gets its own freshly simulated bursts, started from independent
    equilibrium draws (no shared reference trajectories);
  - 1M independent evaluation starts and no cell masking in the read-out;
  - each estimate is compared with what MD itself reads through the same read-out
    (exp16_calibrate.py), so read-out bias cancels;
  - baselines get the same 100k training steps as the geometric-horizon model's main checkpoint,
    and the multi-lag emulator sees every lag equally often;
  - the classical baseline uses all pairs of frames 10 steps apart inside the bursts.

Plan fixed before running: 4M transitions; burst lengths 10 and 50; five seeds; geometric-horizon
model with mean horizon 100 and 1000 steps, all four combinations reported. The main comparison is
the geometric-horizon model at 100k steps against the multi-lag emulator rolled out and the classical
all-pairs estimate on the same bursts. Later checkpoints (to 200k steps) are reported separately.

Output: timescales in time units (not ratios), exp16_runs/n{n}_s{seed}.json.
Usage: BETA=4 python exp16_high_barrier.py n seed
"""
import copy
import json
import os
import sys
import time
import numpy as np
import torch
from common import BETA, simulate, assign, MDN, LagMDN, FRAME
from exp16_common import eq_samples, counts, slow_eig, t_from_lam, t_from_mu, NCELL

torch.set_num_threads(1)
N, SEED = int(sys.argv[1]), int(sys.argv[2])
TRANS = int(os.environ.get("TRANS", 4_000_000))
BASE_STEPS = int(os.environ.get("BASE_STEPS", 100_000))
GH_STEPS = int(os.environ.get("GH_STEPS", 200_000))
N_EVAL = int(os.environ.get("N_EVAL", 1_000_000))
BS, GAMMAS = 1024, (0.99, 0.999)
B = TRANS // N
t0 = time.time()

x0 = eq_samples(B, 100_000 + 1000 * SEED + N)
bursts_np = np.concatenate([x0[None], simulate(B, N, seed=200_000 + 1000 * SEED + N, x0=x0)]).transpose(1, 0, 2)
bursts_np = np.ascontiguousarray(bursts_np, dtype=np.float32)            # (B, N+1, 2)
bursts = torch.as_tensor(bursts_np)
xe = np.load("ref_exp16_eval.npy")[:N_EVAL]; a_e = assign(xe); xe_t = torch.as_tensor(xe)
keep = np.bincount(a_e, minlength=NCELL) > 0                             # every cell with an evaluation start


def read(y):
    """Second eigenvalue of the grid matrix from evaluation starts to model outputs y."""
    return slow_eig(counts(a_e, assign(np.clip(np.nan_to_num(y.numpy()), -3.5, 3.5))), keep)


def chunked(fn, z, chunk=250_000):
    return torch.cat([fn(z[i:i + chunk]) for i in range(0, len(z), chunk)]).clamp(-3.5, 3.5)


row = dict(beta=BETA, n=N, seed=SEED, bursts=B, trans=TRANS, base_steps=BASE_STEPS, gh_steps=GH_STEPS, n_eval=len(xe))
save = lambda: (os.makedirs("exp16_runs", exist_ok=True),
                json.dump(row, open(f"exp16_runs/n{N}_s{SEED}.json", "w"), indent=1))

# ---- classical grid model from the bursts
ab = assign(bursts_np)
all_cells = np.ones(NCELL, bool)
for lag in sorted({1, 10, N}):
    row[f"classical_all_pairs_lag{lag}"] = t_from_lam(slow_eig(counts(ab[:, :-lag].ravel(), ab[:, lag:].ravel()), all_cells), lag)
side = np.where(bursts_np[..., 0] < -0.5, -1, np.where(bursts_np[..., 0] > 0.5, 1, 0))
row["bursts_touching_both_side_wells"] = int(((side == -1).any(1) & (side == 1).any(1)).sum())

# ---- one-step emulator, rolled out 100 steps
torch.manual_seed(SEED)
m1 = MDN(K=12); opt = torch.optim.Adam(m1.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, BASE_STEPS)
for _ in range(BASE_STEPS):
    b = torch.randint(0, B, (BS,)); i = torch.randint(0, N, (BS,))
    loss = m1.nll(bursts[b, i], bursts[b, i + 1]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
z = xe_t
for _ in range(100):
    z = chunked(m1.sample, z)
row["one_step_rollout_lag100"] = t_from_lam(read(z), 100)
row["seconds_one_step"] = round(time.time() - t0); save()

# ---- multi-lag emulator (all lags 1..n equally often), rolled out in steps of n
torch.manual_seed(SEED)
ml = LagMDN(); opt = torch.optim.Adam(ml.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, BASE_STEPS)
for _ in range(BASE_STEPS):
    b = torch.randint(0, B, (BS,)); d = torch.randint(1, N + 1, (BS,))
    i = (torch.rand(BS) * (N - d + 1)).long().clamp(max=N - 1); j = torch.minimum(i + d, torch.full_like(i, N))
    lt = torch.log((j - i).float() * FRAME)[:, None]
    loss = ml.nll(bursts[b, i], lt, bursts[b, j]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
ltn = float(np.log(N * FRAME))
lstep = lambda z: ml.sample(z, torch.full((len(z), 1), ltn))
z = xe_t
for k in range(1, 1000 // N + 1):
    z = chunked(lstep, z)
    if k * N in (100, 1000):
        row[f"multi_lag_rollout_lag{k * N}"] = t_from_lam(read(z), k * N)
row["seconds_multi_lag"] = round(time.time() - t0); save()

# ---- geometric-horizon model, n-step bootstrapping (as Exp 12)
for g in GAMMAS:
    torch.manual_seed(SEED)
    m = MDN(K=12); tgt = copy.deepcopy(m); opt = torch.optim.Adam(m.parameters(), lr=5e-4)
    geo = torch.distributions.Geometric(probs=torch.tensor(1 - g)); ck = {}
    for step in range(1, GH_STEPS + 1):
        b = torch.randint(0, B, (BS,)); i = torch.randint(0, N, (BS,)); k = geo.sample((BS,)).long()
        direct = k < (N - i)
        y_real = bursts[b, torch.where(direct, i + k + 1, torch.full_like(i, N))]
        y_boot = tgt.sample(bursts[b, N]).clamp(-3.5, 3.5)
        loss = m.nll(bursts[b, i], torch.where(direct[:, None], y_real, y_boot))
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for p, q in zip(tgt.parameters(), m.parameters()):
                p.mul_(0.995).add_(q, alpha=0.005)
        if step * 8 % GH_STEPS == 0:                                      # eight checkpoints
            ck[str(step)] = t_from_mu(read(chunked(tgt.sample, xe_t)), g)
    row[f"geometric_horizon_g{g}"] = ck
    row[f"seconds_gh_{g}"] = round(time.time() - t0); save()
print(json.dumps(row), flush=True)
