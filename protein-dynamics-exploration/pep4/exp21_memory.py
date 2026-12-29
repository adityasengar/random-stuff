"""Exp 21: where does the memory of a unit at a 50 ps step come from? (MD only, training peptides)

Exp 20 found that rollouts which reproduce the 50 ps transition rates relax too fast at longer lags.
Two explanations are tested here on MD alone.

  re-crossings     brief excursions over a state boundary. Test: core-set states (a frame keeps the
                   state of the last core its torsion visited), cores of 2.0 to 0.5 kT.
  hidden states    the unit's rates depend on something else that changes slowly. Test: a Markov
                   model at 50 ps on the unit's state together with the states of more of the
                   peptide (its residue, the whole peptide; also with finer states, basins of 1 kT).

The same measurement for every row: fit the 50 ps Markov model on one 50 ns half of a trajectory,
simulate it for 50 ns eight times, read the unit's slowest relaxation time at a lag of 500 ps from
each simulated chain with the estimator used for MD, and divide the mean (of the logs) by the time
read from the MD half itself. 1.0 means the 50 ps model reproduces the unit's 500 ps relaxation.
Model and MD are read at equal length, because near the resolution of the lag a shorter trajectory
reads a longer time (the first version of this script compared a model's exact prediction with a
finite MD estimate, and selected units on the noisy 500 ps time; both inflated the effect).

Units: relaxation time at a 50 ps lag of at least 250 ps over the whole 100 ns (basin states) and at
least 50 transitions. A joint model with many states and few frames memorises its trajectory; the
number of joint states is printed for that reason.

  python exp21_memory.py
"""
import warnings
import numpy as np
from pep_common import split, have, fit_states, slow_time, rows
from exp20_rollout import frames, count, unit_times, TORS, NS

LAG = 50; N = 150; R = 8; MAXU = 150
warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)


def t500(u, ku):
    """Slowest relaxation time of a state sequence (frames, replicas) at a lag of ten steps, one value per replica."""
    out = []
    for r in range(u.shape[1]):
        C = np.zeros((ku, ku)); np.add.at(C, (u[:-10, r], u[10:, r]), 1.0); out.append(slow_time(rows(C), 10 * LAG) if (C.sum(1) > 0).all() else np.nan)
    return np.array(out)


def model_over_md(unit, joint):
    """(simulated 50 ps Markov model on (unit, joint)) / MD, for the unit's 500 ps time; and the number of joint states."""
    ku = unit.max() + 1; actual = t500(unit[:, None], ku)[0]
    if not np.isfinite(actual):
        return np.nan, 0
    code = np.unique(np.column_stack([unit, joint]), axis=0, return_inverse=True)[1].ravel(); m = code.max() + 1
    C = np.zeros((m, m)); np.add.at(C, (code[:-1], code[1:]), 1.0); occ = C.sum(1)
    P = np.where(occ[:, None] > 0, C / np.maximum(occ, 1)[:, None], np.bincount(code, minlength=m)[None] / len(code))   # a state seen only at the end restarts from the occupancies
    cum = np.cumsum(P, 1); lab = np.zeros(m, int); lab[code] = unit; s = np.full(R, code[0]); sim = np.empty((len(unit), R), int); sim[0] = lab[s]
    for t in range(1, len(unit)):
        s = np.minimum((rng.random(R)[:, None] > cum[s]).sum(1), m - 1); sim[t] = lab[s]
    x = np.log(t500(sim, ku)); x = x[np.isfinite(x)]
    return (np.exp(x.mean()) / actual if len(x) else np.nan), m


train = have(split("4AA_train.csv")); names = train[:N]; tor = np.array([TORS[s % 6] for s in range(NS)])
D = {c: frames(names, fit_states(names, core=c), LAG) for c in (None, 2.0, 1.0, 0.5)}; fine = frames(names, fit_states(names, min_depth=1.0, core=None), LAG)["st"]
base = D[None]; K = int(base["st"].max()) + 1; k = base["k"]; F = base["st"].shape[1]
S = base["st"].transpose(1, 0, 2)[:, :, None, :]; C1 = count(S, K, 1); t50 = unit_times(C1, k, LAG); ntr = (C1 * ~np.eye(K, dtype=bool)).sum((-1, -2))
res = lambda p, s: slice((s // 6) * 6, (s // 6) * 6 + 6)
rows_ = [("unit alone, basin states", lambda p, s: base["st"][p][:, s], None)] + \
        [(f"unit alone, cores of {c} kT", (lambda c: lambda p, s: D[c]["st"][p][:, s])(c), None) for c in (2.0, 1.0, 0.5)] + \
        [("unit and its residue", lambda p, s: base["st"][p][:, s], lambda p, s: base["st"][p][:, res(p, s)]),
         ("unit and its residue, finer states", lambda p, s: base["st"][p][:, s], lambda p, s: fine[p][:, res(p, s)]),
         ("unit and the whole peptide", lambda p, s: base["st"][p][:, s], lambda p, s: base["st"][p])]
print(f"{N} training peptides. Median over units of (50 ps Markov model, simulated) / MD for the unit's relaxation time at a 500 ps lag; equal lengths (50 ns).")
print("In brackets: units x halves that gave a value, and the median number of states of the model.\n")
print(f"{'model':38s}" + "".join(f"{t:>22s}" for t in ("psi", "chi1", "chi2", "chi3")))
for name, getu, getj in rows_:
    line = f"{name:38s}"
    for t in ("psi", "chi1", "chi2", "chi3"):
        us = np.argwhere((k >= 2) & (tor == t)[None] & (ntr >= 50) & np.isfinite(t50) & (t50 >= 250))[:MAXU]; r, ms = [], []
        for p, s in us:
            for h in (slice(0, F // 2), slice(F // 2, F)):
                unit = getu(p, s)[h].astype(int); joint = getj(p, s)[h].reshape(len(unit), -1) if getj else np.zeros((len(unit), 0), int)
                if unit.max() == unit.min():
                    continue
                x, m = model_over_md(unit, joint)
                if np.isfinite(x):
                    r.append(x); ms.append(m)
        line += (f"{np.median(r):.2f} ({len(r)}; {np.median(ms):.0f})" if len(r) >= 5 else "-").rjust(22)
    print(line, flush=True)
