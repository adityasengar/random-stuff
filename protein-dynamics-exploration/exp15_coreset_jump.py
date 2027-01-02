"""Exp 15: event-based jump model (the "predict the next event, not the next frame" idea from video).

The molecular-dynamics analogue is a jump process between cores: the model says which basin comes
next and how long the wait is. Here the kinetic part is estimated by counting, which is the best
case for the idea (no network error):
   cores      high-density regions found from the training frames (steepest ascent on a smoothed
              histogram; a core is the part of a basin above half its peak density)
   label      each frame carries the last core its burst visited
   rates      k_ij = (number of i -> j events) / (time spent with label i); censoring by the end of
              a burst is handled by the time-at-risk denominator
   timescales from the eigenvalues of the rate matrix

Two treatments of the frames before a burst first touches a core:
   discard    they carry no label
   basin      they get the label of the basin they sit in
   oracle     they get the true last-core label from the long trajectory the burst was cut from
              (a diagnostic: not available when only bursts exist)
Compared with a classical grid MSM at the longest lag in the burst. Values are estimate / reference.
Usage: [POT=.. TAG=.. TREF=.. TRANS=..] python exp15_coreset_jump.py n_steps seed
"""
import json
import os
import sys
import numpy as np
from scipy import ndimage
from common import assign, count_matrix, FRAME, XLIM, YLIM, TAG, POT
from ghm_common import T_REF, NT, n, top_eigs, ratio_lam, make_bursts, ref

N, SEED = int(sys.argv[1]), int(sys.argv[2])
G = 40                                                    # fine grid for core finding
bursts, f0, w0 = make_bursts(SEED, N, return_index=True)  # (B, N+1, 2)
PEAK_CUT = float(os.environ.get("PEAK_CUT", 1e-5))        # first run used 1e-3, which lost the third well at BETA=4
B = len(bursts)


def cell(p):
    ix = np.clip(((p[..., 0] - XLIM[0]) / (XLIM[1] - XLIM[0]) * G).astype(int), 0, G - 1)
    iy = np.clip(((p[..., 1] - YLIM[0]) / (YLIM[1] - YLIM[0]) * G).astype(int), 0, G - 1)
    return ix * G + iy


c = cell(bursts)                                          # (B, N+1)
H = ndimage.gaussian_filter(np.bincount(c.ravel(), minlength=G * G).reshape(G, G).astype(float), 1.0)
# steepest ascent: every cell points to its highest neighbour (or itself), then follow to the peak
idx = np.arange(G * G).reshape(G, G); best = idx.copy(); bv = H.copy()
for dx in (-1, 0, 1):
    for dy in (-1, 0, 1):
        sh = np.full_like(H, -1.0); si = idx.copy()
        xs = slice(max(dx, 0), G + min(dx, 0)); xt = slice(max(-dx, 0), G + min(-dx, 0))
        ys = slice(max(dy, 0), G + min(dy, 0)); yt = slice(max(-dy, 0), G + min(-dy, 0))
        sh[xt, yt] = H[xs, ys]; si[xt, yt] = idx[xs, ys]
        up = sh > bv; best[up] = si[up]; bv[up] = sh[up]
peak = best.ravel().copy()
for _ in range(G * G):
    nxt = peak[peak]
    if (nxt == peak).all():
        break
    peak = nxt
peaks = [p for p in np.unique(peak) if H.ravel()[p] > PEAK_CUT * H.max()]
basin = np.full(G * G, -1); core = np.full(G * G, -1)
for k, p in enumerate(peaks):
    basin[peak == p] = k
    core[(peak == p) & (H.ravel() > 0.5 * H.ravel()[p])] = k
K = len(peaks)

lab_core = core[c]                                        # (B, N+1), -1 outside cores
row = dict(pot=POT + TAG, n=N, seed=SEED, bursts=B, n_cores=K,
           share_frames_in_cores=float((lab_core >= 0).mean()))
# diagnostic: the true last-core label of every frame, from the long trajectory the burst was cut from
full = core[cell(ref)]                                    # (frames, walkers)
for t in range(1, len(full)):
    full[t] = np.where(full[t] >= 0, full[t], full[t - 1])
oracle = full[f0[:, None] + np.arange(N + 1)[None], w0[:, None]]
for mode in ("discard", "basin", "oracle"):
    s = lab_core.copy()
    if mode == "basin":
        s[:, 0] = np.where(s[:, 0] >= 0, s[:, 0], basin[c[:, 0]])
    if mode == "oracle":
        s = oracle.copy()
    for t in range(1, N + 1):                             # forward fill the last core visited
        s[:, t] = np.where(s[:, t] >= 0, s[:, t], s[:, t - 1])
    a, b = s[:, :-1].ravel(), s[:, 1:].ravel(); ok = a >= 0
    Cn = count_matrix(a[ok], b[ok], K).astype(float)
    T = Cn.sum(1) * FRAME                                 # time at risk per label
    Fl = Cn - np.diag(np.diag(Cn)); Fl = (Fl + Fl.T) / 2  # symmetrised event counts
    Q = Fl / np.maximum(T, 1e-12)[:, None]; Q -= np.diag(Q.sum(1))
    ev = np.sort(np.real(np.linalg.eigvals(Q)))[::-1][1:1 + NT]
    row[f"jump_model_{mode}"] = [float(v) for v in (-1.0 / np.minimum(ev, -1e-12)) / T_REF[:len(ev)]]
    row[f"events_{mode}"] = float(Fl.sum())

row["peak_cut"] = PEAK_CUT
Cg = count_matrix(assign(bursts[:, 0]), assign(bursts[:, -1]), n)
kk = (Cg.sum(1) >= 5) & (Cg.sum(0) > 0)                  # end points only; see exp12c for the all-pairs version
row["classical_grid_lag_n"] = ratio_lam(top_eigs(Cg, kk), N) if kk.sum() > NT + 1 else None
os.makedirs("exp15_runs", exist_ok=True)
json.dump(row, open(f"exp15_runs/{POT}{TAG}_n{N}_s{SEED}.json", "w"), indent=1)
print(json.dumps(row), flush=True)
