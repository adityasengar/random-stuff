"""Exp 3 (idea B): calibrate a biased emulator to ONE 'experimental' kinetic number.

'Experiment' = autocorrelation of a left/right probe at a long delay (from the true model).
Calibration = minimal-change (maximum-caliber) tilt of the emulator's flows:
    P_ij  ~  P_emu_ij * exp(lam * o_i * o_j),   lam chosen so the probe's ACF matches.
Question: do quantities the experiment did NOT see get better too?
Baseline: global time rescaling of the emulator so that the same number matches.
"""
import json
import numpy as np
from scipy.optimize import brentq
from common import timescales, stationary, NX, NY, XLIM, YLIM, FRAME

d = np.load("msm_mats.npz"); T_true, T_emu, keep = d["T_true"], d["T_emu"], d["keep"]
lag = 10 * FRAME
cx = XLIM[0] + (keep // NY + 0.5) * (XLIM[1] - XLIM[0]) / NX
cy = YLIM[0] + (keep % NY + 0.5) * (YLIM[1] - YLIM[0]) / NY
o = np.where(cx < 0, 1.0, -1.0)                 # probe seen by the 'experiment': left vs right
h = (cy > 1.0).astype(float)                    # held-out probe: upper well occupancy
K = 30                                          # experimental delay = 30 time units


def acf(T, f, k):
    """Autocorrelation after k steps (k may be fractional; uses the eigendecomposition)."""
    pi = stationary(T); g = f - pi @ f
    w, V = np.linalg.eig(T)
    Tk = np.real(V @ np.diag(np.clip(np.real(w), 0, 1) ** k) @ np.linalg.inv(V))
    return float((pi * g) @ Tk @ g / ((pi * g) @ g))


def tilt(lam):
    pi = stationary(T_emu)
    P = pi[:, None] * T_emu * np.exp(lam * np.outer(o, o))
    P = (P + P.T) / 2
    return P / P.sum(1, keepdims=True)


target = acf(T_true, o, K)
lam = brentq(lambda l: acf(tilt(l), o, K) - target, -3, 3)
T_cal = tilt(lam)
# baseline: rescale time so the probe ACF matches -> emulator step corresponds to lag*s
s = brentq(lambda s_: acf(T_emu, o, K / s_) - target, 0.2, 5)


def report(name, T, step):
    pi = stationary(T); pt = stationary(T_true)
    ts = timescales(T, step)
    macro = lambda p: np.array([p[(cx < 0) & (cy <= 1)].sum(), p[(cx >= 0) & (cy <= 1)].sum(), p[cy > 1].sum()])
    k_held = 5.0 / step                          # held-out probe at a 5 time-unit delay
    r = dict(t1=float(ts[0]), t2=float(ts[1]), acf_probe=acf(T, o, K * lag / step),
             acf_heldout=acf(T, h, k_held), pop_err=float(np.abs(macro(pi) - macro(pt)).sum() / 2))
    print(f"{name:22s} t1={r['t1']:6.1f}  t2={r['t2']:5.2f}  probe ACF@30={r['acf_probe']:.3f}  "
          f"held-out ACF@5={r['acf_heldout']:.3f}  population error={r['pop_err']:.3f}")
    return r


out = dict(lam=float(lam), time_scale=float(s),
           truth=report("truth (MD)", T_true, lag), emulator=report("emulator", T_emu, lag),
           maxcal=report("max-caliber calibrated", T_cal, lag),
           rescale=report("time-rescaled", T_emu, lag * s))
json.dump(out, open("exp3_results.json", "w"), indent=1)
