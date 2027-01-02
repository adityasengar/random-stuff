"""Exp 10: a rate-matrix kinetic layer trained on SHORT lags, tested on LONG timescales.

Architecture
   chi(x)   soft membership of configuration x in K states (small network)
   Q        K x K reversible rate matrix (learned parameters)
   lag tau  enters only through  K_tau = expm(Q * tau)   -> every lag shares one set of rates
   p_tau(y | x) / mu(y)  =  sum_ij chi_i(x) [expm(Q tau)]_ij chi_j(y) / pi_j
Trained by maximum likelihood of this density ratio on pairs at lags 0.1, 0.2 and 0.5 only.
Timescales are read off the eigenvalues of Q. For a long lag the emulator is
   j ~ chi(x)^T expm(Q tau),   y ~ equilibrium frames re-weighted by chi_j   (no long-lag data used).

Three-well system; the slowest relaxation time is about 92 (grid MSM at lag 10), i.e. 180x the
longest training lag. Everything is reported as estimate / 92.0.

Baselines on the same training pairs
   grid MSM at each training lag (classical, 120 cells)
   crisp K-state MSM at lag 0.5 (states = argmax chi of the trained model)
   lag-conditioned mixture-density emulator, rolled out 20 x 0.5 to reach lag 10
Ablation: the same layer trained on a single lag (no cross-lag sharing).

Usage: python exp10_rate_matrix_layer.py [pairs_per_lag] [n_seeds]
"""
import json
import sys
import numpy as np
import torch
import torch.nn as nn
from common import assign, count_matrix, rev_T, timescales, FRAME, NX, NY

torch.set_num_threads(4)
NPER = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 3
TRAIN_LAGF = (1, 2, 5)                      # frames -> lags 0.1, 0.2, 0.5
TEST_LAGF = 100                             # lag 10
ref = np.load("ref.npy")                    # (frames, walkers, 2)
n = NX * NY
T_REF = 92.0


def pairs(lagf, idx=None):
    X = ref[:-lagf].reshape(-1, 2); Y = ref[lagf:].reshape(-1, 2)
    return (X, Y) if idx is None else (X[idx], Y[idx])


# evaluation set at the long lag
Xl, Yl = pairs(TEST_LAGF)
ev = np.random.default_rng(0).choice(len(Xl), 500_000, replace=False)
xe, ye = Xl[ev], Yl[ev]; a_e = assign(xe)
C_md = count_matrix(a_e, assign(ye), n); keep = C_md.sum(1) > 10
t_md10 = timescales(rev_T(C_md[np.ix_(keep, keep)]), TEST_LAGF * FRAME)[0]
print(f"MD slowest timescale from grid MSM at lag 10: {t_md10:.1f}   pairs per training lag: {NPER}", flush=True)


def grid_t1(y_pred):
    C = count_matrix(a_e, assign(np.clip(np.nan_to_num(y_pred), -3, 3)), n)
    kk = keep & (C.sum(1) + C.sum(0) > 0)
    return float(timescales(rev_T(C[np.ix_(kk, kk)]), TEST_LAGF * FRAME)[0])


class RateLayer(nn.Module):
    def __init__(self, K, h=64):
        super().__init__()
        self.K = K
        self.net = nn.Sequential(nn.Linear(2, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, K))
        self.a = nn.Parameter(torch.full((K, K), -3.0) + 0.1 * torch.randn(K, K))

    def chi(self, x):
        return torch.softmax(self.net(x), -1)

    def Q(self, pi):
        S = torch.exp((self.a + self.a.T) / 2) * (1 - torch.eye(self.K))     # symmetric flows
        Q = S / pi[:, None]                                                  # detailed balance wrt pi
        return Q - torch.diag(Q.sum(1))

    def loss(self, batches):
        """batches: list of (x, y, tau). Returns negative mean log density ratio."""
        chis = [(self.chi(x), self.chi(y), tau) for x, y, tau in batches]
        pi = torch.cat([c for cx, cy, _ in chis for c in (cx, cy)]).mean(0)
        Q = self.Q(pi); tot = 0.0
        for cx, cy, tau in chis:
            Kt = torch.linalg.matrix_exp(Q * tau)
            tot = tot - torch.log(((cx @ Kt) * (cy / pi)).sum(-1) + 1e-12).mean()
        return tot / len(chis), pi

    @torch.no_grad()
    def rates(self, x_all):
        pi = self.chi(x_all).mean(0)
        Q = self.Q(pi)
        w = torch.linalg.eigvals(Q).real.sort(descending=True).values
        return pi, Q, (-1.0 / w[1:3]).numpy()


def train_layer(data, K, seed, steps=6000, bs=2048, lr=2e-3):
    torch.manual_seed(seed)
    m = RateLayer(K)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        batches = []
        for x, y, tau in data:
            i = torch.randint(0, len(x), (bs,)); batches.append((x[i], y[i], tau))
        loss, _ = m.loss(batches)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m


class LagMDN(nn.Module):
    """Monolithic lag-conditioned mixture-density emulator p(y | x, tau)."""
    def __init__(self, K=8, h=64):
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


rows = []
for seed in range(NSEED):
    rng = np.random.default_rng(100 + seed)
    data, raw = [], {}
    for lf in TRAIN_LAGF:
        X, Y = pairs(lf); idx = rng.choice(len(X), NPER, replace=False)
        raw[lf] = (X[idx], Y[idx])
        data.append((torch.as_tensor(X[idx]), torch.as_tensor(Y[idx]), lf * FRAME))
    x_all = torch.cat([d[0] for d in data] + [d[1] for d in data])
    row = dict(seed=seed)

    # classical grid MSM at each training lag
    for lf in TRAIN_LAGF:
        C = count_matrix(assign(raw[lf][0]), assign(raw[lf][1]), n); kg = C.sum(1) >= 5
        row[f"grid_msm_lag{lf * FRAME:g}"] = float(timescales(rev_T(C[np.ix_(kg, kg)]), lf * FRAME)[0] / T_REF)

    # rate-matrix layer, all training lags, several K
    for K in (3, 6, 12):
        m = train_layer(data, K, seed)
        pi, Q, ts = m.rates(x_all)
        row[f"rate_layer_K{K}"] = float(ts[0] / T_REF); row[f"rate_layer_K{K}_t2"] = float(ts[1])
        if K == 6:
            # crisp MSM on the learned states at lag 0.5
            with torch.no_grad():
                sa = m.chi(data[-1][0]).argmax(1).numpy(); sb = m.chi(data[-1][1]).argmax(1).numpy()
            Cc = count_matrix(sa, sb, K) + 1e-9
            row["crisp_states_K6_lag0.5"] = float(timescales(rev_T(Cc), 0.5, k=1)[0] / T_REF)
            # end-to-end emulator at lag 10: destination state from expm(Q*10), landing frame from
            # equilibrium frames re-weighted by chi_j (training frames only)
            with torch.no_grad():
                Kt = torch.linalg.matrix_exp(Q * (TEST_LAGF * FRAME))
                pj = (m.chi(torch.as_tensor(xe)) @ Kt).numpy()
                pool = x_all[torch.randperm(len(x_all))[:200_000]]
                cp = m.chi(pool).numpy()
            j = (pj.cumsum(1) > rng.random((len(pj), 1))).argmax(1)
            y_pred = np.empty_like(xe)
            for s in range(K):
                sel = np.flatnonzero(j == s)
                if len(sel):
                    w = cp[:, s] / cp[:, s].sum()
                    y_pred[sel] = pool.numpy()[rng.choice(len(pool), len(sel), p=w)]
            row["rate_layer_K6_emulated_lag10"] = grid_t1(y_pred) / T_REF
            # ablation: single training lag
            for lf_i, lf in enumerate(TRAIN_LAGF):
                ms = train_layer([data[lf_i]], 6, seed)
                row[f"single_lag{lf * FRAME:g}_K6"] = float(ms.rates(x_all)[2][0] / T_REF)

    # monolithic lag-conditioned emulator, same pairs; roll out 20 x 0.5 to reach lag 10
    torch.manual_seed(seed)
    em = LagMDN(); opt = torch.optim.Adam(em.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 9000)
    for _ in range(9000):
        d = data[np.random.randint(len(data))]; i = torch.randint(0, len(d[0]), (512,))
        loss = em.nll(d[0][i], torch.full((512, 1), float(np.log(d[2]))), d[1][i])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    w = torch.as_tensor(xe); lt = torch.full((len(w), 1), float(np.log(0.5)))
    for _ in range(20):
        w = torch.cat([em.sample(w[i:i + 250_000], lt[i:i + 250_000]) for i in range(0, len(w), 250_000)]).clamp(-3, 3)
    row["mono_lag_emulator_rollout_lag10"] = grid_t1(w.numpy()) / T_REF

    rows.append(row)
    print(f"seed {seed}", flush=True)
    for k_, v in row.items():
        if k_ != "seed":
            print(f"   {k_:34s} {v:.2f}", flush=True)
    json.dump(dict(t_ref=T_REF, t_md_lag10=float(t_md10), pairs_per_lag=NPER, rows=rows),
              open(f"exp10_results_{NPER}.json", "w"), indent=1)
