"""Alanine dipeptide (ACE-ALA-NME, 22 atoms) with Amber ff99SB-ILDN and OBC2 implicit solvent,
as a batched PyTorch energy function so that thousands of copies can be simulated at once on CPU.

Parameters are read from the OpenMM System, so nothing is typed in by hand. `python ff.py` checks
energies and forces against OpenMM on configurations from a short OpenMM run.

Units: nm, ps, amu, kJ/mol (forces in kJ/mol/nm = amu nm/ps^2).
"""
import math
import numpy as np
import torch

COULOMB = 138.935456
KB = 0.0083144626  # kJ/mol/K
HEAVY = [1, 4, 5, 6, 8, 10, 14, 15, 16, 18]      # CH3 C O | N CA CB C O | N C
PHI, PSI = (4, 6, 8, 14), (6, 8, 14, 16)


def openmm_system(implicit=True, constraints=None):
    import openmm.app as app
    from openmmtools import testsystems
    ts = testsystems.AlanineDipeptideVacuum(constraints=None)
    files = ("amber99sbildn.xml", "amber99_obc.xml") if implicit else ("amber99sbildn.xml",)
    system = app.ForceField(*files).createSystem(ts.topology, nonbondedMethod=app.NoCutoff, constraints=constraints)
    import openmm.unit as u
    return ts.topology, system, np.array(ts.positions.value_in_unit(u.nanometer))


def extract(system):
    """Force-field parameters as plain arrays."""
    import openmm as mm
    import openmm.unit as u
    n = system.getNumParticles()
    p = {"n": n, "mass": np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(n)])}
    for f in system.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            b = [f.getBondParameters(i) for i in range(f.getNumBonds())]
            p["bond_idx"] = np.array([[x[0], x[1]] for x in b])
            p["bond_r0"] = np.array([x[2].value_in_unit(u.nanometer) for x in b])
            p["bond_k"] = np.array([x[3].value_in_unit(u.kilojoule_per_mole / u.nanometer ** 2) for x in b])
        elif isinstance(f, mm.HarmonicAngleForce):
            a = [f.getAngleParameters(i) for i in range(f.getNumAngles())]
            p["ang_idx"] = np.array([[x[0], x[1], x[2]] for x in a])
            p["ang_t0"] = np.array([x[3].value_in_unit(u.radian) for x in a])
            p["ang_k"] = np.array([x[4].value_in_unit(u.kilojoule_per_mole / u.radian ** 2) for x in a])
        elif isinstance(f, mm.PeriodicTorsionForce):
            t = [f.getTorsionParameters(i) for i in range(f.getNumTorsions())]
            p["tor_idx"] = np.array([[x[0], x[1], x[2], x[3]] for x in t])
            p["tor_n"] = np.array([x[4] for x in t], float)
            p["tor_ph"] = np.array([x[5].value_in_unit(u.radian) for x in t])
            p["tor_k"] = np.array([x[6].value_in_unit(u.kilojoule_per_mole) for x in t])
        elif isinstance(f, mm.NonbondedForce):
            q, sig, eps = [], [], []
            for i in range(n):
                c, s, e = f.getParticleParameters(i)
                q.append(c.value_in_unit(u.elementary_charge)); sig.append(s.value_in_unit(u.nanometer))
                eps.append(e.value_in_unit(u.kilojoule_per_mole))
            q, sig, eps = map(np.array, (q, sig, eps))
            qq = np.outer(q, q); ss = 0.5 * (sig[:, None] + sig[None]); ee = np.sqrt(np.outer(eps, eps))
            for k in range(f.getNumExceptions()):
                i, j, cp, s, e = f.getExceptionParameters(k)
                qq[i, j] = qq[j, i] = cp.value_in_unit(u.elementary_charge ** 2)
                ss[i, j] = ss[j, i] = s.value_in_unit(u.nanometer)
                ee[i, j] = ee[j, i] = e.value_in_unit(u.kilojoule_per_mole)
            iu = np.triu_indices(n, 1)
            keep = (np.abs(qq[iu]) > 0) | (ee[iu] > 0)
            p["nb_i"], p["nb_j"] = iu[0][keep], iu[1][keep]
            p["nb_qq"], p["nb_sig"], p["nb_eps"] = qq[iu][keep], ss[iu][keep], ee[iu][keep]
            p["charge"] = q
        elif isinstance(f, mm.GBSAOBCForce):
            g = [f.getParticleParameters(i) for i in range(n)]
            p["gb_radius"] = np.array([x[1].value_in_unit(u.nanometer) for x in g])
            p["gb_scale"] = np.array([x[2] for x in g])
            p["gb_eps_in"], p["gb_eps_out"] = f.getSoluteDielectric(), f.getSolventDielectric()
            p["gb_sa"] = f.getSurfaceAreaEnergy().value_in_unit(u.kilojoule_per_mole / u.nanometer ** 2)
    return p


class AlaFF:
    def __init__(self, params, dtype=torch.float32):
        t = lambda k, dt=dtype: torch.as_tensor(params[k], dtype=dt)
        L = lambda k: torch.as_tensor(params[k], dtype=torch.long)
        self.n = params["n"]; self.dtype = dtype
        self.bi, self.br0, self.bk = L("bond_idx"), t("bond_r0"), t("bond_k")
        self.ai, self.at0, self.ak = L("ang_idx"), t("ang_t0"), t("ang_k")
        self.ti, self.tn, self.tph, self.tk = L("tor_idx"), t("tor_n"), t("tor_ph"), t("tor_k")
        self.ni, self.nj = L("nb_i"), L("nb_j")
        self.nqq, self.nsig, self.neps = t("nb_qq") * COULOMB, t("nb_sig"), t("nb_eps")
        self.gb = "gb_radius" in params
        if self.gb:
            n = self.n
            self.q = t("charge"); self.rad = t("gb_radius"); self.orad = self.rad - 0.009
            self.sr = t("gb_scale") * self.orad
            off = ~torch.eye(n, dtype=torch.bool)
            self.pi, self.pj = off.nonzero(as_tuple=True)                      # ordered pairs i != j
            iu = torch.triu_indices(n, n, 1); self.ui, self.uj = iu[0], iu[1]
            self.pref = -0.5 * COULOMB * (1 / params["gb_eps_in"] - 1 / params["gb_eps_out"])
            self.sa = 4 * math.pi * params["gb_sa"]

    @staticmethod
    def dihedral(x, idx):
        p0, p1, p2, p3 = (x[:, idx[:, k]] for k in range(4))
        b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
        b1n = b1 / b1.norm(dim=-1, keepdim=True)
        v = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
        w = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
        return torch.atan2((torch.cross(b1n, v, dim=-1) * w).sum(-1), (v * w).sum(-1))

    def energy(self, x):
        """x: (B, 22, 3) in nm -> (B,) in kJ/mol."""
        d = (x[:, self.bi[:, 0]] - x[:, self.bi[:, 1]]).norm(dim=-1)
        e = (0.5 * self.bk * (d - self.br0) ** 2).sum(-1)
        u = x[:, self.ai[:, 0]] - x[:, self.ai[:, 1]]; v = x[:, self.ai[:, 2]] - x[:, self.ai[:, 1]]
        cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1))
        e = e + (0.5 * self.ak * (torch.acos(cos.clamp(-0.999999, 0.999999)) - self.at0) ** 2).sum(-1)
        e = e + (self.tk * (1 + torch.cos(self.tn * self.dihedral(x, self.ti) - self.tph))).sum(-1)
        r2 = ((x[:, self.ni] - x[:, self.nj]) ** 2).sum(-1); ir = r2.rsqrt()
        s6 = (self.nsig * ir) ** 6
        e = e + (4 * self.neps * (s6 * s6 - s6) + self.nqq * ir).sum(-1)
        if self.gb:
            B = x.shape[0]
            r = (x[:, self.pi] - x[:, self.pj]).norm(dim=-1)                  # (B, n(n-1))
            or1, sr2 = self.orad[self.pi], self.sr[self.pj]
            U = r + sr2; D = (r - sr2).abs(); Lw = torch.maximum(or1.expand_as(D), D)
            term = 0.5 * (1 / Lw - 1 / U + 0.25 * (r - sr2 ** 2 / r) * (1 / U ** 2 - 1 / Lw ** 2) + 0.5 * torch.log(Lw / U) / r)
            term = torch.where(or1 < sr2 - r, term + (1 / or1 - 1 / Lw), term)         # atom i inside j's sphere
            term = torch.where(r + sr2 > or1, term, torch.zeros_like(term))
            I = term.view(B, self.n, self.n - 1).sum(-1)
            psi = I * self.orad
            Bo = 1 / (1 / self.orad - torch.tanh(psi - 0.8 * psi ** 2 + 4.85 * psi ** 3) / self.rad)
            e = e + (self.sa * (self.rad + 0.14) ** 2 * (self.rad / Bo) ** 6 + self.pref * self.q ** 2 / Bo).sum(-1)
            r2u = ((x[:, self.ui] - x[:, self.uj]) ** 2).sum(-1); bb = Bo[:, self.ui] * Bo[:, self.uj]
            f = torch.sqrt(r2u + bb * torch.exp(-r2u / (4 * bb)))
            e = e + (2 * self.pref * self.q[self.ui] * self.q[self.uj] / f).sum(-1)
        return e

    def force(self, x):
        x = x.detach().requires_grad_(True)
        e = self.energy(x)
        return -torch.autograd.grad(e.sum(), x)[0], e.detach()


def torsions(x):
    """phi, psi in radians for x of shape (..., 22, 3) (numpy or torch)."""
    xt = torch.as_tensor(x); sh = xt.shape[:-2]
    idx = torch.tensor([PHI, PSI])
    return AlaFF.dihedral(xt.reshape(-1, 22, 3), idx).reshape(*sh, 2)


if __name__ == "__main__":
    import openmm as mm, openmm.unit as u, openmm.app as app
    for implicit in (False, True):
        top, system, pos = openmm_system(implicit)
        ff = AlaFF(extract(system), dtype=torch.float64)
        integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 1 * u.femtosecond)
        sim = app.Simulation(top, system, integ, mm.Platform.getPlatformByName("Reference"))
        sim.context.setPositions(pos); sim.minimizeEnergy()
        xs, es, fs = [], [], []
        for k in range(20):
            sim.step(500)
            st = sim.context.getState(getPositions=True, getEnergy=True, getForces=True)
            xs.append(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
            es.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
            fs.append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
        x = torch.tensor(np.array(xs)); f, e = ff.force(x)
        de = np.abs(e.numpy() - np.array(es)).max(); df = np.abs(f.numpy() - np.array(fs)).max()
        print(f"implicit={implicit}: max |dE| = {de:.2e} kJ/mol, max |dF| = {df:.2e} kJ/mol/nm "
              f"(force scale {np.abs(np.array(fs)).mean():.0f})")
