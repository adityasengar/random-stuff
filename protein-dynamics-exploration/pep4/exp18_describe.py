"""Exp 18, description of the test peptides: how many transitions stand behind each unit and behind each peptide's slowest unit.

Uses each test peptide's full 100 ns and the states fitted on the training peptides. Run after exp18_pooling.py.
The "slowest unit" is picked from the peptide's own counts, so with few transitions it is a noisy pick.
"""
import numpy as np
from pep_common import split, have, fit_states, units, counts, rows, slow_time

LAG = 50
train = have(split("4AA_train.csv")); test = have(split("4AA_test.csv")); states = fit_states(train)
ev, slowest = {}, []
for n in test:
    best = (0, None, 0)
    for u in units(n, states):
        C = counts(u["d"], u["k"], LAG); off = C.sum() - np.trace(C); ev.setdefault(u["tor"], []).append(off)
        t = slow_time(rows(C), LAG)
        if np.isfinite(t) and t > best[0]:
            best = (t, u["tor"], off)
    slowest.append(best)
print(f"{len(test)} test peptides, lag {LAG} ps. Transitions per unit in 100 ns:")
for t, v in sorted(ev.items()):
    v = np.array(v)
    print(f"  {t:5s} units {len(v):4d}  median {np.median(v):6.0f}  none {np.mean(v == 0):.2f}  1 to 4 {np.mean((v > 0) & (v < 5)):.2f}  5 to 19 {np.mean((v >= 5) & (v < 20)):.2f}  20 or more {np.mean(v >= 20):.2f}")
tor = [s[1] for s in slowest]
print("slowest unit of each test peptide, from its own counts:")
for k in sorted(set(tor)):
    tt = np.array([s[0] for s in slowest if s[1] == k]); nn = np.array([s[2] for s in slowest if s[1] == k])
    print(f"  {k}: {len(tt)} peptides, relaxation time median {np.median(tt):.0f} ps (quartiles {np.percentile(tt, 25):.0f} to {np.percentile(tt, 75):.0f}), "
          f"transitions behind it: median {np.median(nn):.0f}, share under 10: {np.mean(nn < 10):.2f}")
alln = np.array([s[2] for s in slowest])
print(f"all peptides: transitions behind the slowest unit: median {np.median(alln):.0f}, share under 10: {np.mean(alln < 10):.2f}, under 20: {np.mean(alln < 20):.2f}")
