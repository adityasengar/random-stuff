"""Exp 5 (idea B follow-up): does calibrating on ONE measured process fix a SECOND, unmeasured one?

Run with POT=two_slow TAG=_2s. System has two slow processes: x-flip (~30) and y-flip (~5.5).
'Experiment' sees only the x probe (ACF at delay 10). Held out: the y probe.
Calibrations compared
  maxcal    minimal-change tilt of emulator flows on the measured probe
  rescale   global time rescaling
  gamma     mechanism-informed: one global noise scale of the emulator's kernel, fitted to the probe
"""
import json
import numpy as np
import torch
from scipy.optimize import brentq
from common import (MDN, assign, count_matrix, rev_T, timescales, stationary, train_mdn, emu_step,
                    NX, NY, XLIM, YLIM, FRAME, TAG)

torch.set_num_threads(2)
LAGF = 10; lag = LAGF * FRAME
ref = np.load(f"ref{TAG}.npy")
X = ref[:-LAGF].reshape(-1, 2); Y = ref[LAGF:].reshape(-1, 2)
n_all = NX * NY
rng = np.random.default_rng(0)
ev = rng.choice(len(X), 1_000_000, replace=False); xe, ye = X[ev], Y[ev]; a = assign(xe)
C = count_matrix(a, assign(ye), n_all); keep = np.flatnonzero(C.sum(1) > 2000)
sub = np.ix_(keep, keep)
T_true = rev_T(C[sub])
cx = XLIM[0] + (keep // NY + 0.5) * (XLIM[1] - XLIM[0]) / NX
cy = YLIM[0] + (keep % NY + 0.5) * (YLIM[1] - YLIM[0]) / NY
ox, oy = np.sign(cx), np.sign(cy)
KX, KY = 10.0, 5.0                              # delays (time units) for measured / held-out probe


def acf(T, f, k):
    pi = stationary(T); g = f - pi @ f
    w, V = np.linalg.eig(T)
    Tk = np.real(V @ np.diag(np.clip(np.real(w), 0, 1) ** k) @ np.linalg.inv(V))
    return float((pi * g) @ Tk @ g / ((pi * g) @ g))


def relax(T, f, delay, step):                   # effective relaxation time of a probe
    return -delay / np.log(acf(T, f, delay / step))


out = []
for seed in (0, 1, 2):
    tr = np.random.default_rng(100 + seed).choice(len(X), 30_000, replace=False)
    m = train_mdn(X[tr], Y[tr], seed=seed)
    T_of = lambda g: rev_T(count_matrix(a, assign(emu_step(m, xe, gamma=g)), n_all)[sub])
    T_emu = T_of(1.0)
    target = acf(T_true, ox, KX / lag)
    # maximum caliber on the measured probe
    def tilt(l):
        pi = stationary(T_emu); P = pi[:, None] * T_emu * np.exp(l * np.outer(ox, ox)); P = (P + P.T) / 2
        return P / P.sum(1, keepdims=True)
    T_mc = tilt(brentq(lambda l: acf(tilt(l), ox, KX / lag) - target, -3, 3))
    s = brentq(lambda s_: acf(T_emu, ox, KX / lag / s_) - target, 0.2, 5)
    gs = np.linspace(0.80, 1.05, 11)
    errs = [acf(T_of(g), ox, KX / lag) - target for g in gs]
    g_best = float(gs[int(np.argmin(np.abs(errs)))]); T_g = T_of(g_best)
    row = dict(seed=seed, gamma=g_best, time_scale=float(s))
    for name, T, step in (("truth", T_true, lag), ("emulator", T_emu, lag), ("maxcal", T_mc, lag),
                          ("rescale", T_emu, lag * s), ("gamma", T_g, lag)):
        row[name] = dict(x_relax=float(relax(T, ox, KX, step)), y_relax=float(relax(T, oy, KY, step)))
    out.append(row)
    print(f"seed {seed}: gamma={g_best:.3f} time-scale={s:.2f}")
    for name in ("truth", "emulator", "maxcal", "rescale", "gamma"):
        print(f"   {name:9s} measured x-relaxation={row[name]['x_relax']:6.2f}   held-out y-relaxation={row[name]['y_relax']:5.2f}",
              flush=True)
json.dump(out, open("exp5_results.json", "w"), indent=1)
