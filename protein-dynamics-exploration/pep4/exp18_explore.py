"""Exp 18, step 0: choose state definitions and the lag on TRAINING peptides only.

Prints, for the training peptides downloaded so far: the states found per (residue type, torsion);
how the slowest relaxation time of the units depends on the lag; and how many transitions a unit
sees in 100 ns. Nothing here touches the test peptides.
"""
import sys
import numpy as np
from pep_common import split, have, fit_states, units, counts, rows, slow_time

names = have(split("4AA_train.csv")); print(len(names), "training peptides")
states = fit_states(names)
print("\nstates per (residue, torsion): number, centres in degrees, pooled populations")
for (r, t), s in sorted(states.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    if len(s["bounds"]) >= 2:
        print(f"  {t:5s} {r}: {len(s['bounds'])}  " + "  ".join(f"{c:6.0f} ({p:.3f})" for c, p in zip(s["centre"], s["pop"])))
print("  single-basin (no unit):", " ".join(f"{r}:{t}" for (r, t), s in sorted(states.items(), key=lambda kv: (kv[0][1], kv[0][0])) if len(s["bounds"]) < 2))

lags = [1, 2, 5, 10, 20, 50, 100]
tab = {}; ev = {}
for n in names:
    for u in units(n, states):
        ts = [slow_time(rows(counts(u["d"], u["k"], l)), l) for l in lags]
        C = counts(u["d"], u["k"], 20); off = C.sum() - np.trace(C)
        tab.setdefault(u["tor"], []).append(ts); ev.setdefault(u["tor"], []).append(off)
print("\nslowest relaxation time of a unit (ps), median over units, by lag (ps); and ratio to the lag-100 value")
print("  torsion  units  " + "  ".join(f"{l:>6d}" for l in lags))
for t, v in sorted(tab.items()):
    v = np.array(v); ok = np.isfinite(v).all(1); med = np.median(v[ok], 0); rel = np.median(v[ok] / v[ok][:, -1:], 0)
    print(f"  {t:7s} {ok.sum():4d}/{len(v):<4d} " + "  ".join(f"{x:6.0f}" for x in med)); print("                   " + "  ".join(f"{x:6.2f}" for x in rel))
    slow = ok & (v[:, -1] > 500)
    if slow.sum() >= 3:
        print(f"    units slower than 500 ps ({slow.sum()}): " + "  ".join(f"{x:6.2f}" for x in np.median(v[slow] / v[slow][:, -1:], 0)))
print("\ntransitions per unit in 100 ns at lag 20 ps: quartiles, and share of units with fewer than 10 / 30 / 100")
for t, v in sorted(ev.items()):
    v = np.array(v); print(f"  {t:5s} n={len(v):4d}  {np.percentile(v, 25):7.0f} {np.percentile(v, 50):7.0f} {np.percentile(v, 75):7.0f}   {np.mean(v < 10):.2f} {np.mean(v < 30):.2f} {np.mean(v < 100):.2f}")
allt = np.concatenate([np.array(v)[:, -1] for v in tab.values()]); allt = allt[np.isfinite(allt)]
print("\nslowest unit time at lag 100 ps over all units: quartiles", np.percentile(allt, [25, 50, 75, 90, 99]).round(0))
