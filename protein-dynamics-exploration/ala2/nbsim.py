"""Compiled (numba) Langevin dynamics for alanine dipeptide: analytic forces for the force field in
ff.py (Amber ff99SB-ILDN, optional OBC2 implicit solvent), one walker per loop iteration, walkers
in parallel. `python nbsim.py` checks forces against the PyTorch version and reports speed.

BAOAB integrator, unconstrained bonds, hydrogen mass 3 amu, 2 fs step, friction 1/ps.
"""
import math
import pickle
import numpy as np
import numba as nb
from ff import COULOMB, KB
from sim import hmr_masses, DT, GAMMA, TEMP


@nb.njit(cache=True, fastmath=True)
def forces(x, f, bi, br0, bk, ai, at0, ak, ti, tn, tph, tk, ni, nj, nqq, nsig, neps,
           gb, q, rad, orad, sr, pref, sa, born, dEdB, dBdI, dtd):
    n = x.shape[0]
    e = 0.0
    for a in range(n):
        f[a, 0] = 0.0; f[a, 1] = 0.0; f[a, 2] = 0.0
    for k in range(bi.shape[0]):
        i, j = bi[k, 0], bi[k, 1]
        dx, dy, dz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
        r = math.sqrt(dx * dx + dy * dy + dz * dz); d = r - br0[k]
        e += 0.5 * bk[k] * d * d
        g = -bk[k] * d / r
        f[i, 0] += g * dx; f[i, 1] += g * dy; f[i, 2] += g * dz
        f[j, 0] -= g * dx; f[j, 1] -= g * dy; f[j, 2] -= g * dz
    for k in range(ai.shape[0]):
        i, j, l = ai[k, 0], ai[k, 1], ai[k, 2]
        ux, uy, uz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
        vx, vy, vz = x[l, 0] - x[j, 0], x[l, 1] - x[j, 1], x[l, 2] - x[j, 2]
        ru = math.sqrt(ux * ux + uy * uy + uz * uz); rv = math.sqrt(vx * vx + vy * vy + vz * vz)
        c = (ux * vx + uy * vy + uz * vz) / (ru * rv)
        if c > 0.999999: c = 0.999999
        if c < -0.999999: c = -0.999999
        th = math.acos(c); d = th - at0[k]
        e += 0.5 * ak[k] * d * d
        g = ak[k] * d / math.sqrt(1.0 - c * c)          # -dE/dcos
        fix = g * (vx / (ru * rv) - c * ux / (ru * ru)); fiy = g * (vy / (ru * rv) - c * uy / (ru * ru)); fiz = g * (vz / (ru * rv) - c * uz / (ru * ru))
        flx = g * (ux / (ru * rv) - c * vx / (rv * rv)); fly = g * (uy / (ru * rv) - c * vy / (rv * rv)); flz = g * (uz / (ru * rv) - c * vz / (rv * rv))
        f[i, 0] += fix; f[i, 1] += fiy; f[i, 2] += fiz
        f[l, 0] += flx; f[l, 1] += fly; f[l, 2] += flz
        f[j, 0] -= fix + flx; f[j, 1] -= fiy + fly; f[j, 2] -= fiz + flz
    for k in range(ti.shape[0]):
        i, j, l, m = ti[k, 0], ti[k, 1], ti[k, 2], ti[k, 3]
        # b1 = xj - xi, b2 = xl - xj, b3 = xm - xl
        b1x, b1y, b1z = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1], x[j, 2] - x[i, 2]
        b2x, b2y, b2z = x[l, 0] - x[j, 0], x[l, 1] - x[j, 1], x[l, 2] - x[j, 2]
        b3x, b3y, b3z = x[m, 0] - x[l, 0], x[m, 1] - x[l, 1], x[m, 2] - x[l, 2]
        n1x, n1y, n1z = b1y * b2z - b1z * b2y, b1z * b2x - b1x * b2z, b1x * b2y - b1y * b2x
        n2x, n2y, n2z = b2y * b3z - b2z * b3y, b2z * b3x - b2x * b3z, b2x * b3y - b2y * b3x
        n1s = n1x * n1x + n1y * n1y + n1z * n1z; n2s = n2x * n2x + n2y * n2y + n2z * n2z
        b2s = b2x * b2x + b2y * b2y + b2z * b2z; b2n = math.sqrt(b2s)
        yy = b2n * (b1x * n2x + b1y * n2y + b1z * n2z); xx = n1x * n2x + n1y * n2y + n1z * n2z
        phi = math.atan2(yy, xx)
        e += tk[k] * (1.0 + math.cos(tn[k] * phi - tph[k]))
        dE = -tk[k] * tn[k] * math.sin(tn[k] * phi - tph[k])            # dE/dphi
        # gradients of phi (Blondel-Karplus)
        gix, giy, giz = -b2n / n1s * n1x, -b2n / n1s * n1y, -b2n / n1s * n1z
        gmx, gmy, gmz = b2n / n2s * n2x, b2n / n2s * n2y, b2n / n2s * n2z
        p = (b1x * b2x + b1y * b2y + b1z * b2z) / b2s; s = (b3x * b2x + b3y * b2y + b3z * b2z) / b2s
        gjx, gjy, gjz = -gix - p * gix + s * gmx, -giy - p * giy + s * gmy, -giz - p * giz + s * gmz
        glx, gly, glz = -gmx + p * gix - s * gmx, -gmy + p * giy - s * gmy, -gmz + p * giz - s * gmz
        f[i, 0] -= dE * gix; f[i, 1] -= dE * giy; f[i, 2] -= dE * giz
        f[j, 0] -= dE * gjx; f[j, 1] -= dE * gjy; f[j, 2] -= dE * gjz
        f[l, 0] -= dE * glx; f[l, 1] -= dE * gly; f[l, 2] -= dE * glz
        f[m, 0] -= dE * gmx; f[m, 1] -= dE * gmy; f[m, 2] -= dE * gmz
    for k in range(ni.shape[0]):
        i, j = ni[k], nj[k]
        dx, dy, dz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
        ir2 = 1.0 / (dx * dx + dy * dy + dz * dz); ir = math.sqrt(ir2)
        s2 = nsig[k] * nsig[k] * ir2; s6 = s2 * s2 * s2
        e += 4.0 * neps[k] * (s6 * s6 - s6) + nqq[k] * ir
        g = (24.0 * neps[k] * (2.0 * s6 * s6 - s6) + nqq[k] * ir) * ir2
        f[i, 0] += g * dx; f[i, 1] += g * dy; f[i, 2] += g * dz
        f[j, 0] -= g * dx; f[j, 1] -= g * dy; f[j, 2] -= g * dz
    if gb:
        for i in range(n):
            s_ = 0.0
            for j in range(n):
                dtd[i, j] = 0.0
                if i == j: continue
                dx, dy, dz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
                r = math.sqrt(dx * dx + dy * dy + dz * dz)
                U = r + sr[j]
                if U > orad[i]:
                    D = abs(r - sr[j])
                    if orad[i] > D:
                        L = orad[i]; Lp = 0.0
                    else:
                        L = D; Lp = 1.0 if r > sr[j] else -1.0
                    s2 = sr[j] * sr[j]; iL = 1.0 / L; iU = 1.0 / U; ir = 1.0 / r; lg = math.log(L * iU)
                    t = 0.5 * (iL - iU + 0.25 * (r - s2 * ir) * (iU * iU - iL * iL) + 0.5 * lg * ir)
                    dt = 0.5 * (-Lp * iL * iL + iU * iU + 0.25 * (1 + s2 * ir * ir) * (iU * iU - iL * iL)
                                + 0.25 * (r - s2 * ir) * (-2 * iU * iU * iU + 2 * Lp * iL * iL * iL)
                                + 0.5 * ((Lp * iL - iU) * ir - lg * ir * ir))
                    if orad[i] < sr[j] - r:
                        t += 1 / orad[i] - iL; dt += Lp * iL * iL
                    s_ += t; dtd[i, j] = dt * ir
            ps = s_ * orad[i]
            th = math.tanh(ps - 0.8 * ps * ps + 4.85 * ps * ps * ps)
            B = 1.0 / (1.0 / orad[i] - th / rad[i]); born[i] = B
            dBdI[i] = B * B * (1.0 - th * th) * (1.0 - 1.6 * ps + 14.55 * ps * ps) * orad[i] / rad[i]
            rb = rad[i] / B; rb6 = rb * rb * rb; rb6 = rb6 * rb6
            sa_e = sa * (rad[i] + 0.14) * (rad[i] + 0.14) * rb6
            e += sa_e + pref * q[i] * q[i] / B
            dEdB[i] = -6.0 * sa_e / B - pref * q[i] * q[i] / (B * B)
        for i in range(n):
            for j in range(i + 1, n):
                dx, dy, dz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
                r2 = dx * dx + dy * dy + dz * dz; bb = born[i] * born[j]
                ex = math.exp(-r2 / (4.0 * bb)); ff_ = math.sqrt(r2 + bb * ex)
                c = 2.0 * pref * q[i] * q[j]
                e += c / ff_
                dEdf = -c / (ff_ * ff_)
                g = -dEdf * (1.0 - 0.25 * ex) / ff_                   # force = -dE/dr * rhat, r cancels
                f[i, 0] += g * dx; f[i, 1] += g * dy; f[i, 2] += g * dz
                f[j, 0] -= g * dx; f[j, 1] -= g * dy; f[j, 2] -= g * dz
                dfdbb = ex * (1.0 + r2 / (4.0 * bb)) / (2.0 * ff_)
                dEdB[i] += dEdf * dfdbb * born[j]; dEdB[j] += dEdf * dfdbb * born[i]
        for i in range(n):                                            # chain rule through the Born radii
            w = dEdB[i] * dBdI[i]
            for j in range(n):
                if dtd[i, j] != 0.0:
                    g = -w * dtd[i, j]
                    dx, dy, dz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
                    f[i, 0] += g * dx; f[i, 1] += g * dy; f[i, 2] += g * dz
                    f[j, 0] -= g * dx; f[j, 1] -= g * dy; f[j, 2] -= g * dz
    return e


@nb.njit(cache=True)
def _rng(state):
    """xorshift64*; returns a uniform in (0, 1)."""
    s = state[0]
    s ^= s >> np.uint64(12); s ^= s << np.uint64(25); s ^= s >> np.uint64(27)
    state[0] = s
    return (np.float64((s * np.uint64(2685821657736338717)) >> np.uint64(11)) + 0.5) / 9007199254740992.0


@nb.njit(parallel=True, cache=True, fastmath=True)
def run(X, V, states, nsave, stride, out_idx, out, mass, dt, a, kt,
        bi, br0, bk, ai, at0, ak, ti, tn, tph, tk, ni, nj, nqq, nsig, neps, gb, q, rad, orad, sr, pref, sa):
    """Advance every walker nsave*stride steps in place; out[w, s] = positions of atoms out_idx."""
    W, n = X.shape[0], X.shape[1]
    for w in nb.prange(W):
        x = X[w].copy(); v = V[w].copy(); f = np.empty((n, 3)); born = np.empty(n); dEdB = np.empty(n); dBdI = np.empty(n); dtd = np.empty((n, n))
        st = states[w:w + 1]
        forces(x, f, bi, br0, bk, ai, at0, ak, ti, tn, tph, tk, ni, nj, nqq, nsig, neps, gb, q, rad, orad, sr, pref, sa, born, dEdB, dBdI, dtd)
        for s in range(nsave):
            for _ in range(stride):
                for i in range(n):
                    b = math.sqrt(kt * (1.0 - a * a) / mass[i]); h = 0.5 * dt / mass[i]
                    for d in range(0, 3):
                        v[i, d] += h * f[i, d]; x[i, d] += 0.5 * dt * v[i, d]
                    u1 = _rng(st); u2 = _rng(st); u3 = _rng(st); u4 = _rng(st)
                    r1 = math.sqrt(-2.0 * math.log(u1)); r2 = math.sqrt(-2.0 * math.log(u3))
                    v[i, 0] = a * v[i, 0] + b * r1 * math.cos(2 * math.pi * u2)
                    v[i, 1] = a * v[i, 1] + b * r1 * math.sin(2 * math.pi * u2)
                    v[i, 2] = a * v[i, 2] + b * r2 * math.cos(2 * math.pi * u4)
                    for d in range(0, 3):
                        x[i, d] += 0.5 * dt * v[i, d]
                forces(x, f, bi, br0, bk, ai, at0, ak, ti, tn, tph, tk, ni, nj, nqq, nsig, neps, gb, q, rad, orad, sr, pref, sa, born, dEdB, dBdI, dtd)
                for i in range(n):
                    h = 0.5 * dt / mass[i]
                    for d in range(0, 3):
                        v[i, d] += h * f[i, d]
            for k in range(out_idx.shape[0]):
                for d in range(0, 3):
                    out[w, s, k, d] = x[out_idx[k], d]
        X[w] = x; V[w] = v


def ff_args(p):
    gb = "gb_radius" in p
    z = np.zeros(p["n"])
    rad = p["gb_radius"] if gb else z
    orad = rad - 0.009
    return (p["bond_idx"].astype(np.int64), p["bond_r0"], p["bond_k"], p["ang_idx"].astype(np.int64), p["ang_t0"], p["ang_k"],
            p["tor_idx"].astype(np.int64), p["tor_n"], p["tor_ph"], p["tor_k"], p["nb_i"].astype(np.int64), p["nb_j"].astype(np.int64),
            p["nb_qq"] * COULOMB, p["nb_sig"], p["nb_eps"], gb, p["charge"], rad, orad,
            (p["gb_scale"] * orad) if gb else z,
            -0.5 * COULOMB * (1 / p["gb_eps_in"] - 1 / p["gb_eps_out"]) if gb else 0.0,
            4 * math.pi * p["gb_sa"] if gb else 0.0)


class Sim:
    """W walkers of alanine dipeptide. `advance(nsave, stride)` returns saved positions (W, nsave, len(out_idx), 3)."""

    def __init__(self, params, x0, seed, temp=TEMP, dt=DT, gamma=GAMMA, out_idx=None):
        self.args = ff_args(params); self.mass = hmr_masses(params); self.dt = dt
        self.a = math.exp(-gamma * dt); self.kt = KB * temp
        rs = np.random.default_rng(seed)
        self.X = np.array(x0, float).copy()
        self.V = rs.standard_normal(self.X.shape) * np.sqrt(self.kt / self.mass)[None, :, None]
        self.states = rs.integers(1, 2 ** 63, size=self.X.shape[0], dtype=np.uint64)
        self.out_idx = np.arange(params["n"]) if out_idx is None else np.array(out_idx, np.int64)

    def advance(self, nsave, stride):
        out = np.empty((self.X.shape[0], nsave, len(self.out_idx), 3), np.float32)
        run(self.X, self.V, self.states, nsave, stride, self.out_idx, out, self.mass, self.dt, self.a, self.kt, *self.args)
        return out


if __name__ == "__main__":
    import time
    import torch
    from ff import AlaFF
    for tag in ("vac", "obc"):
        p, pos = pickle.load(open(f"params_{tag}.pkl", "rb"))
        s = Sim(p, np.repeat(pos[None], 64, 0), seed=1); s.advance(1, 500)          # decorrelate a little
        ref = AlaFF(p, torch.float64); fr, er = ref.force(torch.tensor(s.X))
        f = np.empty((22, 3)); born = np.empty(22); dEdB = np.empty(22); dBdI = np.empty(22); dtd = np.empty((22, 22)); de = df = 0.0
        for w in range(64):
            e = forces(s.X[w], f, *s.args, born, dEdB, dBdI, dtd)
            de = max(de, abs(e - float(er[w]))); df = max(df, np.abs(f - fr[w].numpy()).max())
        print(f"{tag}: max |dE| = {de:.2e}, max |dF| = {df:.2e} against the PyTorch force field")
        s = Sim(p, np.repeat(pos[None], 256, 0), seed=2); t = time.time(); s.advance(1, 2000); el = time.time() - t
        print(f"{tag}: {256 * 2000 / el:.0f} steps/s on {nb.get_num_threads()} threads -> {256 * 2000 / el * DT * 3.6e-3:.2f} microseconds/hour")
