"""Exp 17 reference: what MD itself reads through the torsion-grid read-out, from the reference
chunks data/ref_*.npy, and the fixed evaluation starts for the emulators.

  python exp17_calib.py            -> exp17_calib.json, data/eval_feats.npy (from chunk 0)
"""
import glob, json, numpy as np
from ala_common import assign, counts, phipsi, its_rows
from feats import featurize

LAGS = (1, 10, 50, 100, 500)
files = sorted(glob.glob("data/ref_*.npy")); per = {l: [] for l in LAGS}; tot = {l: 0 for l in LAGS}; exits = []
for k, f in enumerate(files):
    x = np.load(f); tor = phipsi(x); a = assign(tor)
    exits.append(int(((tor[:, :-1, 0] > 0) & (tor[:, 1:, 0] < 0)).sum()))
    for l in LAGS:
        C = counts(a[:, :-l], a[:, l:]); per[l].append(its_rows(C, l)); tot[l] = tot[l] + C
    if k == 0:
        rs = np.random.default_rng(0); flat = x.reshape(-1, 10, 3); ph = tor[..., 0].ravel()
        idx = np.concatenate([rs.choice(np.flatnonzero(ph > 0), 20000, replace=False), rs.choice(np.flatnonzero(ph < 0), 10000, replace=False)])
        np.save("data/eval_feats.npy", featurize(flat[rs.permutation(idx)]))
out = {"chunks": files, "frames_per_chunk": int(x.shape[0] * (x.shape[1] - 1)), "phi_sign_changes_pos_to_neg_per_chunk": exits,
       "md_read": {f"lag{l}": {"slow": its_rows(tot[l], l)[0], "second": its_rows(tot[l], l)[1]} for l in LAGS},
       "md_read_slow_per_chunk": {f"lag{l}": [p[0] for p in per[l]] for l in LAGS}}
json.dump(out, open("exp17_calib.json", "w"), indent=1)
for l in LAGS:
    print(f"lag {l:4d} ps: slow {out['md_read'][f'lag{l}']['slow']:7.0f}  second {out['md_read'][f'lag{l}']['second']:6.1f}   per chunk {[round(p[0]) for p in per[l]]}")
print("exits per chunk", exits)
