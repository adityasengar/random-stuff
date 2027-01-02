"""Exp 24: intervals for the peptide-level comparison, from the per-peptide ratios stored by exp20_external.py.

  python exp24_intervals.py exp24_runs/same_source.json exp24_runs/mdgen_rep0.json exp24_runs/analog_rep0.json exp24_runs/analog_rep1.json

For every file: median ratio and median absolute log error over the resolved peptides, with bootstrap 95% intervals
over peptides. For every pair of files: the paired difference of log ratios and of absolute log errors, and the
correlation of the per-peptide log ratios (what two sources share is the MD reference, the states fitted on it and
any bias the two sources have in common).
"""
import sys, json, os
import numpy as np

NB = 4000


def boot(v, f, rs):
    b = [f(rs.choice(v, len(v))) for _ in range(NB)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


if __name__ == "__main__":
    rs = np.random.default_rng(0); x = {}
    for path in sys.argv[1:]:
        p = json.load(open(path))["peptide"]; k = os.path.basename(path)[:-5]
        order = np.argsort(p["names"])                      # files may list the peptides in different orders: align by name
        x[k] = np.where(np.array(p["resolved"], bool), np.log(np.array(p["ratios"], float)), np.nan)[order]; v = x[k][np.isfinite(x[k])]
        lo, hi = boot(v, np.median, rs); elo, ehi = boot(v, lambda u: np.median(np.abs(u)), rs)
        print(f"{k:14s} {len(v):3d} peptides  median ratio {np.exp(np.median(v)):.2f} ({np.exp(lo):.2f} to {np.exp(hi):.2f})   median absolute log error {np.median(np.abs(v)):.2f} ({elo:.2f} to {ehi:.2f})   share below 1: {np.mean(v < 0):.2f}")
    ks = list(x)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            if len(x[a]) != len(x[b]) or "same_source" in (a, b):     # a different reference: pairing over peptides means nothing
                continue
            ok = np.isfinite(x[a]) & np.isfinite(x[b]); d = x[a][ok] - x[b][ok]; e = np.abs(x[a][ok]) - np.abs(x[b][ok])
            dl, dh = boot(d, np.median, rs); ml, mh = boot(e, np.mean, rs); nl, nh = boot(e, np.median, rs)
            print(f"{a} minus {b} ({ok.sum()} peptides): log ratio, median {np.median(d):+.2f} ({dl:+.2f} to {dh:+.2f}); absolute log error, mean {e.mean():+.3f} ({ml:+.3f} to {mh:+.3f}), "
                  f"median {np.median(e):+.3f} ({nl:+.3f} to {nh:+.3f}); correlation of log ratios {np.corrcoef(x[a][ok], x[b][ok])[0, 1]:.2f}")
