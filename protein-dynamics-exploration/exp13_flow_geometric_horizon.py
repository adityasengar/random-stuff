"""Exp 13: the geometric-horizon emulator as a flow-matching model (the form a protein model would use).

Model: velocity field v(z, s | x) that transports noise (s = 0) to a sample of m_gamma(. | x) (s = 1).
Training data: bursts of n steps, as in Exp 12. Three ways to train:
   direct  ordinary flow matching on true geometric-horizon pairs (needs long trajectories; reference)
   naive   n-step bootstrapping where the bootstrapped target is a finished SAMPLE of the slowly
           updated model at the burst's last frame, then ordinary flow matching onto it
   td2     n-step bootstrapping of the VELOCITY FIELD (Temporal Difference Flows, Farebrother et al.
           2025): the bootstrapped branch draws an intermediate point z_s by running the slowly
           updated flow from noise to time s at the last frame, and regresses onto that flow's velocity

Constant learning rate; the slowly updated model is evaluated at three checkpoints (ODE_EVAL Euler
steps), and the final model also at 8, 20, 50 and 100 steps. ODE_TRAIN sets the Euler steps used to
draw bootstrapped targets (env; default 8).
Values are estimate / MD reference.
Usage: [POT=.. TAG=..] python exp13_flow_geometric_horizon.py mode gamma n seed
"""
import copy
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from common import TAG, POT
from ghm_common import xe_t, eval_eigs, ratio_mu, make_bursts, geometric_pairs, chunked, TRANS

torch.set_num_threads(1)
MODE, G, N, SEED = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
STEPS = int(os.environ.get("STEPS", 100_000))
BS = 1024
ODE_TRAIN, ODE_EVAL = int(os.environ.get("ODE_TRAIN", 8)), int(os.environ.get("ODE_EVAL", 20))   # Euler steps


class AbsFlow(nn.Module):
    """Velocity field in absolute coordinates, conditioned on the source configuration x."""
    def __init__(self, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))

    def v(self, z, s, x):
        return self.net(torch.cat([z, s, x], -1))

    @torch.no_grad()
    def flow_to(self, x, s_end, steps):
        """Euler integration from noise at s = 0 to s_end (tensor of shape (B, 1))."""
        z = torch.randn(len(x), 2)
        for k in range(steps):
            z = z + self.v(z, s_end * k / steps, x) * (s_end / steps)
        return z

    @torch.no_grad()
    def sample(self, x, steps=ODE_EVAL):
        return self.flow_to(x, torch.ones(len(x), 1), steps)


torch.manual_seed(SEED)
m = AbsFlow(); tgt = copy.deepcopy(m)
opt = torch.optim.Adam(m.parameters(), lr=5e-4)
row = dict(pot=POT + TAG, mode=MODE, gamma=G, n=N, seed=SEED, steps=STEPS, ode_train=ODE_TRAIN,
           ode_eval=ODE_EVAL, checkpoints={})
if MODE == "direct":
    xs, ys = geometric_pairs(G, TRANS, np.random.default_rng(1000 + SEED))
    xs, ys = torch.as_tensor(xs), torch.as_tensor(ys)
else:
    bursts = torch.as_tensor(make_bursts(SEED, N)); B = len(bursts)
    geo = torch.distributions.Geometric(probs=torch.tensor(1 - G))

for step in range(1, STEPS + 1):
    s = torch.rand(BS, 1); z0 = torch.randn(BS, 2)
    if MODE == "direct":
        i = torch.randint(0, len(xs), (BS,)); x, y = xs[i], ys[i]
        zs, u = (1 - s) * z0 + s * y, y - z0
    else:
        b = torch.randint(0, B, (BS,)); i = torch.randint(0, N, (BS,)); k = geo.sample((BS,)).long()
        direct = (k < (N - i))[:, None]
        x = bursts[b, i]; xn = bursts[b, N]
        y_real = bursts[b, torch.where(direct[:, 0], i + k + 1, torch.full_like(i, N))]
        if MODE == "naive":
            y = torch.where(direct, y_real, tgt.sample(xn, ODE_TRAIN).clamp(-3, 3))
            zs, u = (1 - s) * z0 + s * y, y - z0
        else:                                              # td2
            with torch.no_grad():
                zs_b = tgt.flow_to(xn, s, ODE_TRAIN); u_b = tgt.v(zs_b, s, xn)
            zs = torch.where(direct, (1 - s) * z0 + s * y_real, zs_b)
            u = torch.where(direct, y_real - z0, u_b)
    loss = ((m.v(zs, s, x) - u) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        for p, q in zip(tgt.parameters(), m.parameters()):
            p.mul_(0.995).add_(q, alpha=0.005)
    if step in (STEPS // 4, STEPS // 2, STEPS):
        row["checkpoints"][str(step)] = ratio_mu(eval_eigs(chunked(tgt.sample, xe_t)), G)

# the read-out depends on the number of Euler steps used to sample; report the final model at several
row["final_by_ode_steps"] = {str(k): ratio_mu(eval_eigs(chunked(lambda z, k=k: tgt.sample(z, k), xe_t)), G)
                             for k in (8, 20, 50, 100)}
sfx = "" if ODE_TRAIN == 8 else f"_ode{ODE_TRAIN}"
os.makedirs("exp13_runs", exist_ok=True)
json.dump(row, open(f"exp13_runs/{POT}{TAG}_{MODE}_g{G}_n{N}_s{SEED}{sfx}.json", "w"), indent=1)
print(json.dumps(row), flush=True)
