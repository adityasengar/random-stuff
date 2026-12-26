"""Shared toy test bed: 2D three-well potential ("MD"), a grid MSM, and a small learned emulator."""
import numpy as np
import torch
import torch.nn as nn

BETA = 2.5
DT = 0.005
STRIDE = 20          # saved frame spacing = DT*STRIDE = 0.1 time units
FRAME = DT * STRIDE


def grad_V(x, y):
    """Gradient of the Metzner-Schuette three-well potential."""
    e1 = 3 * np.exp(-x**2 - (y - 1 / 3) ** 2)
    e2 = -3 * np.exp(-x**2 - (y - 5 / 3) ** 2)
    e3 = -5 * np.exp(-(x - 1) ** 2 - y**2)
    e4 = -5 * np.exp(-(x + 1) ** 2 - y**2)
    gx = -2 * x * e1 - 2 * x * e2 - 2 * (x - 1) * e3 - 2 * (x + 1) * e4 + 0.8 * x**3
    gy = (-2 * (y - 1 / 3) * e1 - 2 * (y - 5 / 3) * e2 - 2 * y * e3 - 2 * y * e4
          + 0.8 * (y - 1 / 3) ** 3)
    return gx, gy


def simulate(n_walkers, n_frames, seed=0, x0=None):
    """Overdamped Langevin. Returns array (n_frames, n_walkers, 2), float32."""
    rng = np.random.default_rng(seed)
    if x0 is None:
        x = rng.uniform(-1.5, 1.5, n_walkers)
        y = rng.uniform(-0.5, 2.0, n_walkers)
    else:
        x, y = x0[:, 0].astype(np.float64).copy(), x0[:, 1].astype(np.float64).copy()
    s = np.sqrt(2 * DT / BETA)
    out = np.empty((n_frames, n_walkers, 2), dtype=np.float32)
    for f in range(n_frames):
        for _ in range(STRIDE):
            gx, gy = grad_V(x, y)
            x += -DT * gx + s * rng.standard_normal(n_walkers)
            y += -DT * gy + s * rng.standard_normal(n_walkers)
        out[f, :, 0], out[f, :, 1] = x, y
    return out


# ---------- grid discretisation and MSM utilities ----------
NX, NY = 12, 10
XLIM, YLIM = (-2.0, 2.0), (-1.2, 2.4)


def assign(p):
    ix = np.clip(((p[..., 0] - XLIM[0]) / (XLIM[1] - XLIM[0]) * NX).astype(int), 0, NX - 1)
    iy = np.clip(((p[..., 1] - YLIM[0]) / (YLIM[1] - YLIM[0]) * NY).astype(int), 0, NY - 1)
    return ix * NY + iy


def count_matrix(a, b, n):
    C = np.zeros((n, n))
    np.add.at(C, (a.ravel(), b.ravel()), 1.0)
    return C


def rev_T(C):
    """Simple reversible estimate: symmetrise counts."""
    S = C + C.T
    return S / S.sum(1, keepdims=True)


def timescales(T, lag, k=3):
    w = np.sort(np.real(np.linalg.eigvals(T)))[::-1]
    w = np.clip(w[1:k + 1], 1e-12, 1 - 1e-12)
    return -lag / np.log(w)


def stationary(T):
    w, v = np.linalg.eig(T.T)
    p = np.real(v[:, np.argmax(np.real(w))])
    return p / p.sum()


# ---------- emulator: conditional mixture density network p(x_{t+lag} | x_t) ----------
class MDN(nn.Module):
    def __init__(self, K=8, h=64):
        super().__init__()
        self.K = K
        self.net = nn.Sequential(nn.Linear(2, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, K * 5))

    def params(self, x):
        o = self.net(x).view(-1, self.K, 5)
        return o[..., 0], x[:, None, :] + o[..., 1:3], o[..., 3:5].clamp(-6, 2)

    def nll(self, x, y):
        logit, mu, ls = self.params(x)
        lp = -0.5 * (((y[:, None, :] - mu) / ls.exp()) ** 2).sum(-1) - ls.sum(-1)
        return -(torch.logsumexp(torch.log_softmax(logit, -1) + lp, -1)).mean()

    @torch.no_grad()
    def sample(self, x):
        logit, mu, ls = self.params(x)
        k = torch.distributions.Categorical(logits=logit).sample()
        idx = torch.arange(len(x))
        return mu[idx, k] + ls[idx, k].exp() * torch.randn(len(x), 2)


def train_mdn(x, y, epochs=30, seed=0, bs=512, lr=2e-3):
    torch.manual_seed(seed)
    m = MDN()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    steps = max(300, epochs * len(x) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(x), (bs,))
        loss = m.nll(x[i], y[i])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m


def emu_step(m, x, chunk=200000):
    x = torch.as_tensor(x)
    return torch.cat([m.sample(x[i:i + chunk]) for i in range(0, len(x), chunk)]).numpy()
