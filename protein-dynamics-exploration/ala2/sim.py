"""Batched Langevin dynamics (BAOAB) for alanine dipeptide with the PyTorch force field in ff.py.

Unconstrained bonds, hydrogen mass repartitioned to 3 amu, 2 fs step, friction 1/ps, 300 K.
"""
import math
import numpy as np
import torch
from ff import AlaFF, KB

DT, GAMMA, TEMP, HMASS = 0.002, 1.0, 300.0, 3.0


def hmr_masses(params, hmass=HMASS):
    m = np.array(params["mass"], float).copy()
    for i, j in params["bond_idx"]:
        for h, o in ((i, j), (j, i)):
            if params["mass"][h] < 1.5:
                m[o] -= hmass - params["mass"][h]; m[h] = hmass
    return m


class Langevin:
    def __init__(self, params, seed=0, dt=DT, gamma=GAMMA, temp=TEMP, dtype=torch.float32):
        self.ff = AlaFF(params, dtype); self.dt = dt
        self.m = torch.as_tensor(hmr_masses(params), dtype=dtype)[None, :, None]
        self.kt = KB * temp
        self.a = math.exp(-gamma * dt); self.b = torch.sqrt(self.kt * (1 - self.a ** 2) / self.m)
        self.g = torch.Generator().manual_seed(seed)

    def init(self, x):
        self.x = torch.as_tensor(x, dtype=self.ff.dtype).clone()
        self.v = torch.randn(self.x.shape, generator=self.g, dtype=self.ff.dtype) * torch.sqrt(self.kt / self.m)
        self.f, self.e = self.ff.force(self.x)

    def step(self, n):
        x, v, f, dt = self.x, self.v, self.f, self.dt
        for _ in range(n):
            v = v + 0.5 * dt * f / self.m
            x = x + 0.5 * dt * v
            v = self.a * v + self.b * torch.randn(v.shape, generator=self.g, dtype=v.dtype)
            x = x + 0.5 * dt * v
            f, self.e = self.ff.force(x)
            v = v + 0.5 * dt * f / self.m
        self.x, self.v, self.f = x.detach(), v, f

    def kinetic_temperature(self):
        return float((self.m * self.v ** 2).sum() / (3 * self.v.shape[0] * self.v.shape[1] * KB))
