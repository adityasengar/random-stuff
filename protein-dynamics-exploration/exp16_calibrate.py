"""Exp 16, step 1: reference values for the high-barrier system (run with BETA=4).

  python exp16_calibrate.py eval          evaluation starts: 1M independent equilibrium draws
  python exp16_calibrate.py chunk SEED    one long independent MD run (20,000 walkers x 2,000 time units),
                                          reduced to grid count matrices for every read-out used in Exp 16
  python exp16_calibrate.py combine       exact timescale from the Fokker-Planck operator, and what MD
                                          itself reads through each read-out -> exp16_calib.json
"""
import glob
import json
import sys
import numpy as np
from common import BETA, simulate, assign, FRAME
from exp16_common import V, eq_samples, counts, slow_eig, t_from_lam, t_from_mu, NCELL

LAGS, GAMMAS, W, T, BLOCK = (1, 10, 50, 100, 1000), (0.99, 0.999), 20_000, 20_000, 500
mode = sys.argv[1]
if mode == "eval":
    np.save("ref_exp16_eval.npy", eq_samples(1_000_000, 12345).astype(np.float32))
elif mode == "chunk":
    seed = int(sys.argv[2]); x = eq_samples(W, 500_000 + seed)
    a = np.empty((T + 1, W), np.uint8); a[0] = assign(x)
    for b in range(T // BLOCK):
        tr = simulate(W, BLOCK, seed=600_000 + 1000 * seed + b, x0=x); x = tr[-1]
        a[1 + b * BLOCK:1 + (b + 1) * BLOCK] = assign(tr)
    out = {}
    for lag in LAGS:
        C = np.zeros((NCELL, NCELL))
        for f in range(0, T + 1 - lag, 1000):
            e = min(f + 1000, T + 1 - lag); C += counts(a[f:e].ravel(), a[f + lag:e + lag].ravel())
        out[f"lag{lag}"] = C
    rng = np.random.default_rng(700_000 + seed); KMAX = 12_000
    for g in GAMMAS:
        C = np.zeros((NCELL, NCELL))
        for _ in range(10):
            k = np.minimum(rng.geometric(1 - g, 5_000_000) - 1, KMAX)
            f = rng.integers(0, T - KMAX, len(k)); w = rng.integers(0, W, len(k))
            C += counts(a[f, w], a[f + 1 + k, w])
        out[f"geo{g}"] = C
    xs = a_side = None
    np.savez_compressed(f"exp16_calib_{seed}.npz", **out)
    print("chunk", seed, "done", flush=True)
else:
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    h = 0.01; xs = np.arange(-2.8, 2.8 + 1e-9, h); ys = np.arange(-2.2, 3.4 + 1e-9, h)
    X, Y = np.meshgrid(xs, ys, indexing="ij"); v = V(X, Y); nx, ny = v.shape; idx = np.arange(nx * ny).reshape(nx, ny)
    c = 1.0 / (BETA * h * h); rows, cols = [], []; diag = np.zeros(nx * ny)
    for sa, sb in (((slice(0, nx - 1), slice(None)), (slice(1, nx), slice(None))),
                   ((slice(None), slice(0, ny - 1)), (slice(None), slice(1, ny)))):
        i, j = idx[sa].ravel(), idx[sb].ravel(); vi, vj = v[sa].ravel(), v[sb].ravel()
        rows += [i, j]; cols += [j, i]
        np.add.at(diag, i, -c * np.exp(-BETA * (vj - vi) / 2)); np.add.at(diag, j, -c * np.exp(-BETA * (vi - vj) / 2))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    S = sp.csc_matrix((np.full(len(rows), c), (rows, cols)), shape=(nx * ny, nx * ny)) + sp.diags(diag)
    ev = np.sort(sla.eigsh(S, k=3, sigma=1e-9, which="LM", return_eigenvectors=False))[::-1]
    res = dict(beta=BETA, exact_fokker_planck=[float(-1 / e) for e in ev[1:]], chunks=[], md_read={}, md_read_per_chunk={})
    files = sorted(glob.glob("exp16_calib_*.npz")); tot = {}
    keep_eval = np.bincount(assign(np.load("ref_exp16_eval.npy")), minlength=NCELL) > 0
    conv = lambda key, C, kk: (t_from_mu(slow_eig(C, kk), float(key[3:])) if key.startswith("geo")
                               else t_from_lam(slow_eig(C, kk), int(key[3:])))
    for f in files:
        d = np.load(f); res["chunks"].append(f)
        for key in d.files:
            tot[key] = tot.get(key, 0) + d[key]
            res["md_read_per_chunk"].setdefault(key, []).append(conv(key, d[key], keep_eval))
    for key, C in tot.items():
        res["md_read"][key] = dict(eval_cells=conv(key, C, keep_eval), all_cells=conv(key, C, np.ones(NCELL, bool)))
    res["time_units_simulated"] = len(files) * W * T * FRAME
    json.dump(res, open("exp16_calib.json", "w"), indent=1); print(json.dumps(res, indent=1))
