"""Exp 14: one-pass generator trained with a proper scoring rule (the idea from ensemble weather models).

Generator: y = x + net(x, noise), one network call per sample, no density and no ODE.
Loss: energy score with M samples per source,
        E || Y - y ||  -  1/2 E || Y - Y' ||
Used as the geometric-horizon emulator m_gamma(. | x):
   direct  trained on true geometric-horizon pairs (needs long trajectories; reference)
   boot    n-step bootstrapping on bursts, as in Exp 12; a bootstrapped target costs one call

Constant learning rate; the slowly updated model is evaluated at three checkpoints.
Values are estimate / MD reference.
Usage: [POT=.. TAG=..] python exp14_energy_score.py mode gamma n seed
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
BS, M, D = 512, 8, 4


class Gen(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 + D, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))

    def forward(self, x, xi=None):
        xi = torch.randn(*x.shape[:-1], D) if xi is None else xi
        return x + self.net(torch.cat([x, xi], -1))

    @torch.no_grad()
    def sample(self, x):
        return self(x)


def energy_score(Y, y):
    """Y: (B, M, 2) model samples, y: (B, 2) targets."""
    d1 = torch.sqrt(((Y - y[:, None]) ** 2).sum(-1) + 1e-8).mean(1)
    dd = torch.sqrt(((Y[:, :, None] - Y[:, None]) ** 2).sum(-1) + 1e-8)
    d2 = dd.sum((1, 2)) / (M * (M - 1))
    return (d1 - 0.5 * d2).mean()


torch.manual_seed(SEED)
m = Gen(); tgt = copy.deepcopy(m)
opt = torch.optim.Adam(m.parameters(), lr=5e-4)
row = dict(pot=POT + TAG, mode=MODE, gamma=G, n=N, seed=SEED, steps=STEPS, checkpoints={})
if MODE == "direct":
    xs, ys = geometric_pairs(G, TRANS, np.random.default_rng(1000 + SEED))
    xs, ys = torch.as_tensor(xs), torch.as_tensor(ys)
else:
    bursts = torch.as_tensor(make_bursts(SEED, N)); B = len(bursts)
    geo = torch.distributions.Geometric(probs=torch.tensor(1 - G))

for step in range(1, STEPS + 1):
    if MODE == "direct":
        i = torch.randint(0, len(xs), (BS,)); x, y = xs[i], ys[i]
    else:
        b = torch.randint(0, B, (BS,)); i = torch.randint(0, N, (BS,)); k = geo.sample((BS,)).long()
        direct = k < (N - i)
        x = bursts[b, i]
        y_real = bursts[b, torch.where(direct, i + k + 1, torch.full_like(i, N))]
        y = torch.where(direct[:, None], y_real, tgt.sample(bursts[b, N]).clamp(-3, 3))
    loss = energy_score(m(x[:, None, :].expand(-1, M, -1)), y)
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        for p, q in zip(tgt.parameters(), m.parameters()):
            p.mul_(0.995).add_(q, alpha=0.005)
    if step in (STEPS // 4, STEPS // 2, STEPS):
        row["checkpoints"][str(step)] = ratio_mu(eval_eigs(chunked(tgt.sample, xe_t)), G)

os.makedirs("exp14_runs", exist_ok=True)
json.dump(row, open(f"exp14_runs/{POT}{TAG}_{MODE}_g{G}_n{N}_s{SEED}.json", "w"), indent=1)
print(json.dumps(row), flush=True)
