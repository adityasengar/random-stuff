"""Exp 9: emulator with an explicit kinetic layer (toy version).

Factorised model:   p(y | x) = sum_j  K(j | x) * G(y | x, j)
   K  kinetic layer: probability of landing in coarse state j after one lag
        lookup   K(j|x) = T[state(x), j], T a classical MSM on 100 k-means states
        head     K(j|x) = small classifier trained with cross-entropy, 10 k-means states
   G  generator: conditional emulator for the landing position given source x and destination state

Compared with monolithic emulators and a classical fine-grid MSM, on the two-slow-process system
(run with POT=two_slow TAG=_2s). All kinetics are measured on a regular grid that is independent
of the k-means states used by the kinetic layer. Ratios are relative to MD (1.0 = correct).

Also a control demo: tilt the lookup layer so the x-flip should slow down by a chosen factor,
and check that the emulator's output follows while the y-flip stays put.
"""
import json
import os
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import brentq
from common import (assign, count_matrix, rev_T, timescales, stationary, train_mdn, emu_step,
                    train_flow, FRAME, NX, NY, TAG)

torch.set_num_threads(4)
LAGF, M, STEPS = 10, 30_000, 6000
lag = LAGF * FRAME
ref = np.load(f"ref{TAG}.npy")
X = ref[:-LAGF].reshape(-1, 2); Y = ref[LAGF:].reshape(-1, 2)
n = NX * NY
ev = np.random.default_rng(0).choice(len(X), 1_000_000, replace=False)
xe, ye = X[ev], Y[ev]; a = assign(xe)
C_md = count_matrix(a, assign(ye), n); keep = C_md.sum(1) > 20
t_md = timescales(rev_T(C_md[np.ix_(keep, keep)]), lag, k=2)
print(f"MD timescales: slow {t_md[0]:.1f}, second {t_md[1]:.2f}", flush=True)


def ratios(step_fn, rollout=False):
    if not rollout:
        C = count_matrix(a, assign(np.clip(np.nan_to_num(step_fn(xe)), -3, 3)), n)
    else:
        w = xe[:2000].copy(); C = np.zeros((n, n))
        for _ in range(1500):
            w2 = np.clip(np.nan_to_num(step_fn(w)), -3, 3); C += count_matrix(assign(w), assign(w2), n); w = w2
    kk = keep & (C.sum(1) + C.sum(0) > 0)      # a short rollout can miss a rarely visited cell
    return [float(v) for v in timescales(rev_T(C[np.ix_(kk, kk)]), lag, k=2) / t_md]


def kmeans(x, k, rng, iters=40):
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        lab = nearest(x, c)
        for j in range(k):
            if (lab == j).any():
                c[j] = x[lab == j].mean(0)
    return c


def nearest(x, c, chunk=100_000):
    return np.concatenate([((x[i:i + chunk, None, :] - c[None]) ** 2).sum(-1).argmin(1)
                           for i in range(0, len(x), chunk)])


class CondMDN(nn.Module):
    """Mixture density generator for y given source x and destination-state centre c."""
    def __init__(self, K=4, h=64):
        super().__init__()
        self.K = K
        self.net = nn.Sequential(nn.Linear(4, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, K * 5))

    def params(self, x, c):
        o = self.net(torch.cat([x, c], -1)).view(-1, self.K, 5)
        return o[..., 0], c[:, None, :] + o[..., 1:3], o[..., 3:5].clamp(-6, 2)

    def nll(self, x, c, y):
        logit, mu, ls = self.params(x, c)
        lp = -0.5 * (((y[:, None, :] - mu) / ls.exp()) ** 2).sum(-1) - ls.sum(-1)
        return -torch.logsumexp(torch.log_softmax(logit, -1) + lp, -1).mean()

    @torch.no_grad()
    def sample(self, x, c):
        logit, mu, ls = self.params(x, c)
        k = torch.distributions.Categorical(logits=logit).sample(); i = torch.arange(len(x))
        return mu[i, k] + ls[i, k].exp() * torch.randn(len(x), 2)


class CondFlow(nn.Module):
    """Flow-matching generator for (y - c) / scale given source x and destination centre c."""
    def __init__(self, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
        self.scale = 1.0

    def fm_loss(self, x, c, y):
        d1 = (y - c) / self.scale; z0 = torch.randn_like(d1); s = torch.rand(len(x), 1)
        return ((self.net(torch.cat([(1 - s) * z0 + s * d1, s, x, c], -1)) - (d1 - z0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, x, c, steps=10):
        z = torch.randn(len(x), 2)
        for k in range(steps):
            z = z + self.net(torch.cat([z, torch.full((len(x), 1), k / steps), x, c], -1)) / steps
        return c + self.scale * z


def fit(model, loss_fn, seed, steps=STEPS, bs=512, lr=2e-3, N=M):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        loss = loss_fn(torch.randint(0, N, (bs,)))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model


def make_step(kin, gen, cents):
    """kin: function x(np) -> destination state indices; gen: conditional generator."""
    ct = torch.as_tensor(cents, dtype=torch.float32)
    def step(z, chunk=200_000):
        out = []
        for i in range(0, len(z), chunk):
            zz = z[i:i + chunk]; j = kin(zz)
            out.append(gen.sample(torch.as_tensor(zz), ct[j]).numpy())
        return np.concatenate(out)
    return step


def sample_rows(P, rng):
    """One categorical draw per row of P."""
    return (P.cumsum(1) > rng.random((len(P), 1))).argmax(1)


SEEDS = [int(v) for v in os.environ.get("SEEDS", "0,1,2,3").split(",")]
OUT = "exp9_results.json" if len(SEEDS) == 4 else f"exp9_results_seeds{'_'.join(map(str, SEEDS))}.json"
rows = []
for seed in SEEDS:
    rng = np.random.default_rng(100 + seed)
    tr = rng.choice(len(X), M, replace=False); xt, yt = X[tr], Y[tr]
    xT, yT = torch.as_tensor(xt), torch.as_tensor(yt)
    Cg = count_matrix(assign(xt), assign(yt), n); kg = Cg.sum(1) >= 5
    row = dict(seed=seed, classical=[float(v) for v in timescales(rev_T(Cg[np.ix_(kg, kg)]), lag, k=2) / t_md])

    # --- monolithic baselines
    m = train_mdn(xt, yt, epochs=STEPS * 512 // M + 1, seed=seed)
    row["mono_mdn"] = ratios(lambda z: emu_step(m, z)); row["mono_mdn_roll"] = ratios(lambda z: emu_step(m, z), True)
    f = train_flow(xt, yt, n_steps=STEPS, seed=seed)
    fstep = lambda z: np.concatenate([f.sample(torch.as_tensor(z[i:i + 200000]), steps=10).numpy()
                                      for i in range(0, len(z), 200000)])
    row["mono_flow"] = ratios(fstep); row["mono_flow_roll"] = ratios(fstep, True)

    # --- kinetic layer: lookup on 100 states
    c100 = kmeans(np.concatenate([xt, yt]), 100, rng)
    si, sj = nearest(xt, c100), nearest(yt, c100)
    T100 = rev_T(count_matrix(si, sj, 100) + 1e-6 * np.eye(100))
    cj = torch.as_tensor(c100[sj], dtype=torch.float32)
    g100 = CondMDN(); fit(g100, lambda i: g100.nll(xT[i], cj[i], yT[i]), seed)
    r1 = np.random.default_rng(seed)
    kin_lookup = lambda z, T=T100: sample_rows(T[nearest(z, c100)], r1)
    st = make_step(kin_lookup, g100, c100)
    row["layer_lookup100"] = ratios(st); row["layer_lookup100_roll"] = ratios(st, True)

    # --- kinetic layer: neural head on 10 states, with MDN and flow generators
    c10 = kmeans(np.concatenate([xt, yt]), 10, rng)
    sj10 = nearest(yt, c10); lab = torch.as_tensor(sj10); cj10 = torch.as_tensor(c10[sj10], dtype=torch.float32)
    head = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 10))
    fit(head, lambda i: nn.functional.cross_entropy(head(xT[i]), lab[i]), seed)
    def kin_head(z):
        with torch.no_grad():
            return torch.distributions.Categorical(logits=head(torch.as_tensor(z))).sample().numpy()
    g10 = CondMDN(); fit(g10, lambda i: g10.nll(xT[i], cj10[i], yT[i]), seed)
    st = make_step(kin_head, g10, c10)
    row["layer_head10_mdn"] = ratios(st); row["layer_head10_mdn_roll"] = ratios(st, True)
    gf = CondFlow(); gf.scale = float((yT - cj10).std()); fit(gf, lambda i: gf.fm_loss(xT[i], cj10[i], yT[i]), seed)
    st = make_step(kin_head, gf, c10)
    row["layer_head10_flow"] = ratios(st); row["layer_head10_flow_roll"] = ratios(st, True)

    # --- control demo: tilt the lookup layer so the x-flip slows by a chosen factor
    o = np.sign(c100[:, 0]); pi = stationary(T100)
    def tilt(l):
        P = pi[:, None] * T100 * np.exp(l * np.outer(o, o)); P = (P + P.T) / 2
        return P / P.sum(1, keepdims=True)
    base = timescales(T100, lag, k=2)
    demo = {}
    for factor in (1.5, 0.67):
        l = brentq(lambda l_: timescales(tilt(l_), lag, k=1)[0] - factor * base[0], -3, 3)
        Tt = tilt(l); pred = timescales(Tt, lag, k=2) / base
        got = np.array(ratios(make_step(lambda z, T=Tt: sample_rows(T[nearest(z, c100)], r1), g100, c100))) \
            / np.array(row["layer_lookup100"])
        demo[str(factor)] = dict(predicted=[float(v) for v in pred], measured=[float(v) for v in got])
    row["control_demo"] = demo
    rows.append(row)
    print(f"seed {seed}", flush=True)
    for k_, v in row.items():
        if k_ not in ("seed", "control_demo"):
            print(f"   {k_:24s} slow={v[0]:.2f}  second={v[1]:.2f}", flush=True)
    for fac, d in demo.items():
        print(f"   control x{fac}: predicted slow/second change {d['predicted'][0]:.2f}/{d['predicted'][1]:.2f}"
              f"   measured {d['measured'][0]:.2f}/{d['measured'][1]:.2f}", flush=True)
    json.dump(dict(t_md=[float(v) for v in t_md], rows=rows), open(OUT, "w"), indent=1)

print("\nsummary over seeds: mean |log ratio| (slow, second)")
for k_ in [k for k in rows[0] if k not in ("seed", "control_demo")]:
    v = np.abs(np.log(np.array([r[k_] for r in rows])))
    print(f"  {k_:24s} {v[:, 0].mean():.3f}  {v[:, 1].mean():.3f}")
