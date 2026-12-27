"""Emulators for alanine dipeptide in internal-coordinate features (feats.py).

Flow       conditional flow-matching model for x(t + lag) given x(t); lag enters as an input.
KHead      "kinetic layer": classifier for the coarse torsion state of x(t + lag) given x(t).
A factorised emulator samples the destination state from KHead, then the configuration from a Flow
that is also conditioned on that state.
"""
import math
import numpy as np
import torch
import torch.nn as nn
from feats import DIM, NB, NA, NT

NS_SIDE = 6                       # coarse states: 60-degree cells on (phi, psi) -> 36 states
N_STATES = NS_SIDE * NS_SIDE
C0 = NB + NA                      # start of the cos block; sin block starts at C0 + NT


def coarse_state(f):
    """Coarse torsion state of feature vectors (torch)."""
    phi = torch.atan2(f[..., C0 + NT + 1], f[..., C0 + 1]); psi = torch.atan2(f[..., C0 + NT + 2], f[..., C0 + 2])
    b = lambda a: torch.clamp(((a + math.pi) / (2 * math.pi) * NS_SIDE).long(), 0, NS_SIDE - 1)
    return b(phi) * NS_SIDE + b(psi)


def project(f):
    """Put each (cos, sin) pair back on the unit circle."""
    c, s = f[..., C0:C0 + NT], f[..., C0 + NT:]
    r = torch.sqrt(c * c + s * s).clamp_min(1e-6)
    return torch.cat([f[..., :C0], c / r, s / r], -1)


def lag_feat(lag):
    l = torch.log(lag.float()).unsqueeze(-1)
    return torch.cat([l / 3.0, torch.sin(l), torch.cos(l)], -1)


def mlp(i, h, o, layers):
    m = [nn.Linear(i, h), nn.SiLU()]
    for _ in range(layers - 1):
        m += [nn.Linear(h, h), nn.SiLU()]
    return nn.Sequential(*m, nn.Linear(h, o))


class Flow(nn.Module):
    def __init__(self, hidden=256, layers=4, states=False):
        super().__init__()
        self.states = states
        self.emb = nn.Embedding(N_STATES, 16) if states else None
        self.net = mlp(2 * DIM + 16 + 3 + (16 if states else 0), hidden, DIM, layers)
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(100.0), 8)))

    def v(self, z, t, x, lag, st=None):
        te = torch.cat([torch.sin(t[:, None] * self.freq), torch.cos(t[:, None] * self.freq)], -1)
        h = [z, x, te, lag_feat(lag)]
        if self.states:
            h.append(self.emb(st))
        return self.net(torch.cat(h, -1))

    def loss(self, x, lag, y, st=None):
        z0 = torch.randn_like(y); t = torch.rand(len(y))
        zt = (1 - t[:, None]) * z0 + t[:, None] * y
        return ((self.v(zt, t, x, lag, st) - (y - z0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, x, lag, st=None, steps=50):
        z = torch.randn_like(x); h = 1.0 / steps
        for k in range(steps):                                   # midpoint rule: 2 network calls per step
            t = torch.full((len(x),), k * h)
            zm = z + 0.5 * h * self.v(z, t, x, lag, st)
            z = z + h * self.v(zm, t + 0.5 * h, x, lag, st)
        return project(z)


class KHead(nn.Module):
    def __init__(self, hidden=256, layers=3):
        super().__init__()
        self.net = mlp(DIM + 3, hidden, N_STATES, layers)

    def logits(self, x, lag):
        return self.net(torch.cat([x, lag_feat(lag)], -1))

    def loss(self, x, lag, y):
        return nn.functional.cross_entropy(self.logits(x, lag), coarse_state(y))

    @torch.no_grad()
    def sample(self, x, lag, tilt=None):
        lg = self.logits(x, lag)
        if tilt is not None:
            lg = lg + tilt(x)
        return torch.multinomial(torch.softmax(lg, -1), 1).squeeze(-1)


@torch.no_grad()
def emulate(x, lag, flow, head=None, steps=50, chunk=20000, tilt=None):
    """One emulator step for a batch of feature vectors; lag is an int (frames)."""
    out = []
    for i in range(0, len(x), chunk):
        xb = x[i:i + chunk]; lg = torch.full((len(xb),), lag)
        st = head.sample(xb, lg, tilt) if head is not None else None
        out.append(flow.sample(xb, lg, st, steps))
    return torch.cat(out)
