"""Exp 12b: fair read-out for the plain one-step emulator of Exp 12.

Reading any model on the grid at lag 0.1 carries the grid's own discretisation error, so the
one-step emulator of Exp 12 (same data, same seed, same training) is also rolled out 100 steps
and read at lag 10. MD itself is read the same two ways for reference.
With n > 1 the lag-conditioned emulator of Exp 12 is rebuilt too and rolled out in steps of lag n
to the same 100 steps (the multi-lag competitor read fairly). Set LAGCOND_ONLY=1 to skip the rest.
Usage: [POT=two_slow TAG=_2s] python exp12b_rollout_baseline.py n seed
"""
import json
import os
import sys
import numpy as np
import torch
from common import assign, count_matrix, rev_T, MDN, LagMDN, FRAME, NX, NY, TAG, POT

torch.set_num_threads(1)
N, SEED = int(sys.argv[1]), int(sys.argv[2])
BASE_STEPS, TRANS, BS, ROLL = int(os.environ.get("BASE_STEPS", 30_000)), int(os.environ.get("TRANS", 200_000)), 1024, 100
T_REF = np.array([float(v) for v in os.environ["TREF"].split(",")] if "TREF" in os.environ
                 else {"three": [92.0], "two_slow": [29.2, 5.41]}[POT])       # TREF: reference for other settings
NT = len(T_REF)
ref = np.load(f"ref{TAG}.npy"); F, W, _ = ref.shape; n = NX * NY
rng0 = np.random.default_rng(0)
fe, we = rng0.integers(0, F, 300_000), rng0.integers(0, W, 300_000)
xe = ref[fe, we]; a_e = assign(xe); keep = np.bincount(a_e, minlength=n) > 10


def ratio(xa, y, lag_steps):
    C = count_matrix(xa, assign(np.clip(np.nan_to_num(y), -3, 3)), n)
    kk = keep & (C.sum(1) + C.sum(0) > 0)
    w = np.sort(np.real(np.linalg.eigvals(rev_T(C[np.ix_(kk, kk)]))))[::-1]
    return [float(v) for v in (-lag_steps * FRAME / np.log(np.clip(w[1:1 + NT], 1e-6, 1 - 1e-9))) / T_REF]


rng = np.random.default_rng(1000 + SEED)                      # same bursts as Exp 12
B = TRANS // N
f0 = rng.integers(0, F - N, B); w0 = rng.integers(0, W, B)
bursts = ref[f0[:, None] + np.arange(N + 1)[None], w0[:, None]]
xa_t = torch.as_tensor(bursts[:, :-1].reshape(-1, 2)); ya_t = torch.as_tensor(bursts[:, 1:].reshape(-1, 2))
LAGCOND_ONLY = os.environ.get("LAGCOND_ONLY") == "1"
LAG_UNIFORM = os.environ.get("LAG_UNIFORM") == "1"       # audit control: every lag 1..n equally often
OUT_TAG = os.environ.get("OUT_TAG", "")
row = dict(pot=POT + TAG, n=N, seed=SEED, base_steps=BASE_STEPS, trans=TRANS, t_ref=T_REF.tolist(), lag_uniform=LAG_UNIFORM)
if not LAGCOND_ONLY:
    torch.manual_seed(SEED)
    m1 = MDN(K=12); opt = torch.optim.Adam(m1.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, BASE_STEPS)
    for _ in range(BASE_STEPS):
        i = torch.randint(0, len(xa_t), (BS,))
        loss = m1.nll(xa_t[i], ya_t[i]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    step = lambda z: torch.cat([m1.sample(z[i:i + 100_000]) for i in range(0, len(z), 100_000)]).clamp(-3, 3)
    z = torch.as_tensor(xe); y1 = step(z); z = y1
    for _ in range(ROLL - 1):
        z = step(z)
    ok = fe < F - ROLL
    row.update(emulator_read_lag1=ratio(a_e, y1.numpy(), 1), emulator_rollout_read_lag100=ratio(a_e, z.numpy(), ROLL),
               md_read_lag1=ratio(a_e[fe < F - 1], ref[fe[fe < F - 1] + 1, we[fe < F - 1]], 1),
               md_read_lag100=ratio(a_e[ok], ref[fe[ok] + ROLL, we[ok]], ROLL))
if N > 1:
    bt = torch.as_tensor(bursts)
    torch.manual_seed(SEED)                                     # same training as in Exp 12
    ml = LagMDN(); opt = torch.optim.Adam(ml.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, BASE_STEPS)
    for _ in range(BASE_STEPS):
        b = torch.randint(0, B, (BS,))
        if LAG_UNIFORM:
            d = torch.randint(1, N + 1, (BS,)); i = (torch.rand(BS) * (N - d + 1)).long().clamp(max=N - 1); j = torch.minimum(i + d, torch.full_like(i, N))
        else:                                                   # as in Exp 12: P(lag = n) is only 1/n^2
            i = torch.randint(0, N, (BS,))
            j = torch.minimum(i + 1 + (torch.rand(BS) * (N - i)).long(), torch.full_like(i, N))
        lt = torch.log((j - i).float() * FRAME)[:, None]
        loss = ml.nll(bt[b, i], lt, bt[b, j]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    ltn = float(np.log(N * FRAME))
    lstep = lambda z: torch.cat([ml.sample(z[i:i + 100_000], torch.full((len(z[i:i + 100_000]), 1), ltn))
                                 for i in range(0, len(z), 100_000)]).clamp(-3, 3)
    z = torch.as_tensor(xe)
    for _ in range(ROLL // N):
        z = lstep(z)
    row["lag_conditioned_rollout_read_lag100"] = ratio(a_e, z.numpy(), ROLL)
os.makedirs("exp12_runs", exist_ok=True)
json.dump(row, open(f"exp12_runs/{'lagroll' if LAGCOND_ONLY else 'rollout'}_{POT}{TAG}_n{N}_s{SEED}{OUT_TAG}.json", "w"), indent=1)
print(json.dumps(row), flush=True)
