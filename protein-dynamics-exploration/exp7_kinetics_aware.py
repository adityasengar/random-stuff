"""Exp 7: kinetics-aware training.

Idea: estimate the slow modes psi(x) from the SAME training pairs (classical TICA on smooth
features), then add a loss that makes the emulator reproduce how those modes evolve:
        L = L_generative + weight * || E_emulator[psi(y) | x] - psi(y_data) ||^2
(the minimiser has the correct conditional mean of every slow mode, hence the correct timescales
to first order).

Reports, per seed, the emulator/MD ratio of the slowest timescale for
   classical        the TICA / grid-MSM estimate from the training pairs alone (no emulator)
   mdn, mdn+kin     mixture-density emulator without / with the extra loss
   flow, flow+kin   flow-matching emulator without / with the extra loss
and, for the mixture-density emulator, the held-out likelihood (does it reveal the kinetic error?).

Usage: python exp7_kinetics_aware.py [n_pairs] [n_seeds]     (env BETA/TAG select the system)
"""
import json
import sys
import numpy as np
import torch
from common import (MDN, Flow, assign, count_matrix, rev_T, timescales, emu_step, flow_step,
                    FRAME, NX, NY, XLIM, YLIM, TAG)

torch.set_num_threads(2)
M = int(sys.argv[1]) if len(sys.argv) > 1 else 30_000
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 5
LAGF = 10; lag = LAGF * FRAME
ref = np.load(f"ref{TAG}.npy")
X = ref[:-LAGF].reshape(-1, 2); Y = ref[LAGF:].reshape(-1, 2)
n = NX * NY
rng = np.random.default_rng(0)
ev = rng.choice(len(X), 1_000_000, replace=False)
xe, ye = X[ev], Y[ev]; a = assign(xe)
C_md = count_matrix(a, assign(ye), n); keep = C_md.sum(1) > 20
t_md = timescales(rev_T(C_md[np.ix_(keep, keep)]), lag)[0]
print(f"MD slowest timescale {t_md:.1f}   training pairs {M}", flush=True)
xv, yv = torch.as_tensor(xe[:100_000]), torch.as_tensor(ye[:100_000])      # held-out pairs


def ratio(step_fn):
    y1 = np.clip(np.nan_to_num(step_fn(xe)), -3, 3)
    C = count_matrix(a, assign(y1), n)
    return float(timescales(rev_T(C[np.ix_(keep, keep)]), lag)[0] / t_md)


# ---------- slow modes from the training pairs (TICA on normalised radial basis functions) ----------
class SlowModes:
    def __init__(self, x, y, k=3):
        cells = np.flatnonzero(np.bincount(assign(x), minlength=n) >= 5)
        cx = XLIM[0] + (cells // NY + 0.5) * (XLIM[1] - XLIM[0]) / NX
        cy = YLIM[0] + (cells % NY + 0.5) * (YLIM[1] - YLIM[0]) / NY
        self.c = torch.tensor(np.stack([cx, cy], 1), dtype=torch.float32)
        self.s2 = 2 * (0.6 * (XLIM[1] - XLIM[0]) / NX) ** 2
        fx, fy = self.feat(torch.as_tensor(x)).double().numpy(), self.feat(torch.as_tensor(y)).double().numpy()
        N = len(fx)
        C0 = (fx.T @ fx + fy.T @ fy) / (2 * N); C1 = (fx.T @ fy + fy.T @ fx) / (2 * N)
        w, U = np.linalg.eigh(C0); ok = w > 1e-6 * w.max()
        Wh = U[:, ok] / np.sqrt(w[ok])
        lam, Q = np.linalg.eigh(Wh.T @ C1 @ Wh)
        o = np.argsort(-lam)
        self.lam = lam[o]
        self.V = torch.tensor((Wh @ Q[:, o])[:, 1:k + 1], dtype=torch.float32)   # drop constant mode
        self.t1 = -lag / np.log(self.lam[1])

    def feat(self, x):
        d = ((x[..., None, :] - self.c) ** 2).sum(-1)
        return torch.softmax(-d / self.s2, -1)

    def __call__(self, x):
        return self.feat(x) @ self.V


def kin_loss_mdn(m, psi, x, y, S=2):
    logit, mu, ls = m.params(x)
    pk = torch.softmax(logit, -1)[..., None]
    def cond_mean():
        z = mu[:, :, None, :] + ls.exp()[:, :, None, :] * torch.randn(len(x), m.K, S, 2)
        return (pk * psi(z).mean(2)).sum(1)
    t = psi(y)
    return ((cond_mean() - t) * (cond_mean() - t)).sum(-1).mean()   # two independent estimates: unbiased


def flow_sample_grad(m, x, steps=10):
    z = torch.randn(len(x), 2)
    for k in range(steps):
        z = z + m(z, torch.full((len(x), 1), k / steps), x) / steps
    return x + m.scale * z


def train(kind, x, y, seed, psi=None, weight=0.0, steps=6000, bs=512, lr=2e-3):
    torch.manual_seed(seed)
    m = MDN() if kind == "mdn" else Flow()
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    if kind == "flow":
        m.scale = float((y - x).std())
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(x), (bs,))
        xb, yb = x[i], y[i]
        if kind == "mdn":
            loss = m.nll(xb, yb)
            if weight:
                loss = loss + weight * kin_loss_mdn(m, psi, xb[:128], yb[:128])
        else:
            d1 = (yb - xb) / m.scale; z0 = torch.randn(bs, 2); s = torch.rand(bs, 1)
            loss = ((m((1 - s) * z0 + s * d1, s, xb) - (d1 - z0)) ** 2).mean()
            if weight:
                j = slice(0, 128); t = psi(yb[j])
                e1 = psi(flow_sample_grad(m, xb[j])) - t; e2 = psi(flow_sample_grad(m, xb[j])) - t
                loss = loss + weight * (e1 * e2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m


WEIGHTS = dict(mdn=[0.0, 10.0, 100.0], flow=[0.0, 10.0, 100.0])
rows = []
for seed in range(NSEED):
    tr = np.random.default_rng(100 + seed).choice(len(X), M, replace=False)
    xt, yt = X[tr], Y[tr]
    psi = SlowModes(xt, yt)
    Cg = count_matrix(assign(xt), assign(yt), n); kg = Cg.sum(1) >= 5
    row = dict(seed=seed, classical_tica=float(psi.t1 / t_md),
               classical_grid=float(timescales(rev_T(Cg[np.ix_(kg, kg)]), lag)[0] / t_md))
    print(f"seed {seed}  classical: tica={row['classical_tica']:.2f} grid-msm={row['classical_grid']:.2f}", flush=True)
    for kind in ("mdn", "flow"):
        for w in WEIGHTS[kind]:
            m = train(kind, xt, yt, seed, psi, w)
            if kind == "mdn":
                r = ratio(lambda z: emu_step(m, z))
                with torch.no_grad():
                    row[f"mdn_w{w:g}_valnll"] = float(m.nll(xv, yv))
                extra = f"  held-out NLL={row[f'mdn_w{w:g}_valnll']:.4f}"
            else:
                r = ratio(lambda z: np.concatenate([m.sample(torch.as_tensor(z[i:i + 200000]), steps=10).numpy()
                                                    for i in range(0, len(z), 200000)]))
                extra = ""
            row[f"{kind}_w{w:g}"] = r
            print(f"   {kind} weight={w:<5g} ratio={r:.2f}{extra}", flush=True)
    rows.append(row)
    json.dump(dict(t_md=float(t_md), M=M, rows=rows), open(f"exp7_results{TAG}_{M}.json", "w"), indent=1)

print("\nsummary: mean ratio, spread (std) over seeds, mean |log ratio|")
for k in [k for k in rows[0] if k != "seed" and "valnll" not in k]:
    v = np.array([r[k] for r in rows])
    print(f"  {k:16s} mean={v.mean():.2f}  std={v.std():.2f}  mean|log|={np.abs(np.log(v)).mean():.2f}")
