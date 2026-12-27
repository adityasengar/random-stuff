"""Exp 12: stabilising the bootstrapped geometric-horizon emulator with multi-step targets.

Training data: short bursts of n steps (step = 0.1), 200k transitions in total whatever n is.
Model: m_gamma(y | x), the state after a geometrically distributed number of steps (Exp 11).
n-step target for a source frame x_i inside a burst x_0 .. x_n, with k ~ Geometric(1 - gamma):
    k <  n - i :  the real frame x_{i+k+1}
    k >= n - i :  a sample from a slowly updated copy of the model at the burst's last frame x_n
n = 1 is the one-step bootstrapping of Exp 11. Larger n replaces part of the bootstrapping by data.

Convergence is tracked: the slowly updated copy is evaluated at 1/8, 1/4, 1/2 and all of training
(constant learning rate, so the checkpoints are comparable).

Baselines trained on the same bursts
    classical grid MSM at lag 1 step (all transitions) and at lag n (burst end points)
    plain one-step emulator
    lag-conditioned emulator trained on every pair of frames inside a burst, read at lag n

All timescales are reported as estimate / MD reference.
Usage: [POT=two_slow TAG=_2s] python exp12_multistep_bootstrap.py gamma n seed
"""
import copy
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from common import assign, count_matrix, rev_T, MDN, FRAME, NX, NY, TAG, POT

torch.set_num_threads(1)
G, N, SEED = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
STEPS = int(os.environ.get("STEPS", 100_000))
BASE_STEPS = int(os.environ.get("BASE_STEPS", 30_000))
TRANS, BS = int(os.environ.get("TRANS", 200_000)), 1024
T_REF = np.array([float(v) for v in os.environ["TREF"].split(",")] if "TREF" in os.environ
                 else {"three": [92.0], "two_slow": [29.2, 5.41]}[POT])       # TREF: reference for other settings
NT = len(T_REF)
ref = np.load(f"ref{TAG}.npy")
F, W, _ = ref.shape
n = NX * NY
rng0 = np.random.default_rng(0)
xe = ref[rng0.integers(0, F, 300_000), rng0.integers(0, W, 300_000)]
a_e = assign(xe); keep = np.bincount(a_e, minlength=n) > 10
xe_t = torch.as_tensor(xe)


def top_eigs(C, kk):
    w = np.sort(np.real(np.linalg.eigvals(rev_T(C[np.ix_(kk, kk)]))))[::-1]
    return np.clip(w[1:1 + NT], 1e-6, 1 - 1e-9)


def eval_eigs(y):
    C = count_matrix(a_e, assign(np.clip(np.nan_to_num(y), -3, 3)), n)
    return top_eigs(C, keep & (C.sum(1) + C.sum(0) > 0))


def ratio_lam(lam, lag_steps=1):
    return [float(v) for v in (-lag_steps * FRAME / np.log(lam)) / T_REF]


def ratio_mu(mu):
    return ratio_lam(mu / ((1 - G) + G * mu))


class LagMDN(nn.Module):
    """Lag-conditioned mixture-density emulator p(y | x, lag)."""
    def __init__(self, K=12, h=64):
        super().__init__()
        self.K = K
        self.net = nn.Sequential(nn.Linear(3, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, K * 5))

    def params(self, x, lt):
        o = self.net(torch.cat([x, lt], -1)).view(-1, self.K, 5)
        return o[..., 0], x[:, None, :] + o[..., 1:3], o[..., 3:5].clamp(-6, 2)

    def nll(self, x, lt, y):
        logit, mu, ls = self.params(x, lt)
        lp = -0.5 * (((y[:, None, :] - mu) / ls.exp()) ** 2).sum(-1) - ls.sum(-1)
        return -torch.logsumexp(torch.log_softmax(logit, -1) + lp, -1).mean()

    @torch.no_grad()
    def sample(self, x, lt):
        logit, mu, ls = self.params(x, lt)
        k = torch.distributions.Categorical(logits=logit).sample(); i = torch.arange(len(x))
        return mu[i, k] + ls[i, k].exp() * torch.randn(len(x), 2)


def chunked(fn, x, chunk=100_000):
    return torch.cat([fn(x[i:i + chunk]) for i in range(0, len(x), chunk)]).numpy()


# ---- data: B bursts of n steps
rng = np.random.default_rng(1000 + SEED)
B = TRANS // N
f0 = rng.integers(0, F - N, B); w0 = rng.integers(0, W, B)
bursts_np = ref[f0[:, None] + np.arange(N + 1)[None], w0[:, None]]          # (B, N+1, 2)
bursts = torch.as_tensor(bursts_np)
row = dict(pot=POT, gamma=G, n=N, seed=SEED, bursts=B, steps=STEPS)

# ---- classical grid MSMs
xa, ya = bursts_np[:, :-1].reshape(-1, 2), bursts_np[:, 1:].reshape(-1, 2)
C = count_matrix(assign(xa), assign(ya), n)
row["classical_lag1"] = ratio_lam(top_eigs(C, C.sum(1) >= 5))
if N > 1:
    C = count_matrix(assign(bursts_np[:, 0]), assign(bursts_np[:, -1]), n)
    kk = (C.sum(1) >= 5) & (C.sum(0) > 0)
    row["classical_lagn"] = ratio_lam(top_eigs(C, kk), N) if kk.sum() > NT + 1 else None

# ---- plain one-step emulator
torch.manual_seed(SEED)
m1 = MDN(K=12); opt = torch.optim.Adam(m1.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, BASE_STEPS)
xa_t, ya_t = torch.as_tensor(xa), torch.as_tensor(ya)
for _ in range(BASE_STEPS):
    i = torch.randint(0, len(xa_t), (BS,))
    loss = m1.nll(xa_t[i], ya_t[i]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
row["one_step_emulator"] = ratio_lam(eval_eigs(chunked(m1.sample, xe_t)))

# ---- lag-conditioned emulator on every pair inside a burst, read at lag n
if N > 1:
    torch.manual_seed(SEED)
    ml = LagMDN(); opt = torch.optim.Adam(ml.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, BASE_STEPS)
    for _ in range(BASE_STEPS):
        b = torch.randint(0, B, (BS,)); i = torch.randint(0, N, (BS,))
        j = torch.minimum(i + 1 + (torch.rand(BS) * (N - i)).long(), torch.full_like(i, N))   # i < j <= N
        lt = torch.log((j - i).float() * FRAME)[:, None]
        loss = ml.nll(bursts[b, i], lt, bursts[b, j]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    ltn = float(np.log(N * FRAME))
    y = chunked(lambda z: ml.sample(z, torch.full((len(z), 1), ltn)), xe_t)
    row["lag_conditioned_at_n"] = ratio_lam(eval_eigs(y), N)

# ---- bootstrapped geometric-horizon emulator with n-step targets
torch.manual_seed(SEED)
m = MDN(K=12); tgt = copy.deepcopy(m)
opt = torch.optim.Adam(m.parameters(), lr=5e-4)
geo = torch.distributions.Geometric(probs=torch.tensor(1 - G))
row["bootstrapped"] = {}
for step in range(1, STEPS + 1):
    b = torch.randint(0, B, (BS,)); i = torch.randint(0, N, (BS,))
    k = geo.sample((BS,)).long()
    direct = k < (N - i)
    y_real = bursts[b, torch.where(direct, i + k + 1, torch.full_like(i, N))]
    y_boot = tgt.sample(bursts[b, N]).clamp(-3, 3)
    target = torch.where(direct[:, None], y_real, y_boot)
    loss = m.nll(bursts[b, i], target); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        for p, q in zip(tgt.parameters(), m.parameters()):
            p.mul_(0.995).add_(q, alpha=0.005)
    if step in (STEPS // 8, STEPS // 4, STEPS // 2, STEPS):
        row["bootstrapped"][str(step)] = ratio_mu(eval_eigs(chunked(tgt.sample, xe_t)))
row["share_bootstrapped_targets"] = float(1 - direct.float().mean())

os.makedirs("exp12_runs", exist_ok=True)
json.dump(row, open(f"exp12_runs/{POT}{TAG}_g{G}_n{N}_s{SEED}.json", "w"), indent=1)
print(json.dumps(row), flush=True)
