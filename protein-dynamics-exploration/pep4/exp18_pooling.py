"""Exp 18: are transition rates predictable across peptides, and does a pooled prior beat per-peptide counts?

Data: 100 ns of explicit-solvent MD per tetrapeptide (MDGen data set), torsions every 1 ps.
A unit is one torsion of one residue; its states are basins defined per (residue type, torsion) on
the training peptides (pep_common.fit_states). An "event" is a transition i -> j of a unit, counted
on the chain sampled every LAG ps; its "exposure" is the number of steps that start in i.

Design, fixed on training peptides before any test peptide was read (exp18_explore.py):
  - states: basins separated by at least 2 kT in the pooled training histogram; lag 50 ps;
  - priors fitted on training peptides only, for each cell (residue type, torsion, i, j):
      type     pooled rate of the cell (events / exposure over all training units);
      context  Poisson regression of the rate on position (1 to 4) and the left and right neighbour
               (as one of 8 classes, or as the residue itself); neighbour coding and ridge penalty
               are chosen per torsion by cross-validation inside the training set;
  - clustering: events of one trajectory are not independent (the two halves of a trajectory differ
    more than Poisson counts would). The factor c by which they do, per torsion, is measured on the
    training peptides, and counts and exposures are divided by c wherever they are combined with a prior;
  - prior strength: rates of the units of a cell are taken as Gamma-distributed around the prior
    with shape a (one a per torsion and prior), fitted by maximum likelihood on out-of-fold training
    predictions. a is the number of independent observed events the prior is worth;
  - test: for each test peptide, estimate rates from the first T ns (T up to 50) and score them on
    the second 50 ns, which no estimator sees:
      counts   (N + 0.5) / E, per-peptide counts with the Jeffreys prior;
      prior    the pooled prior alone (uses no MD of the test peptide);
      shrunk   (N / c + a) / (E / c + a / prior), the posterior mean.
    Scores: Poisson deviance of the held-out counts, and the error of the unit's slowest relaxation
    time where the held-out half determines it.

  python exp18_pooling.py --dev      # development: training peptides only, every fifth one held out
  python exp18_pooling.py            # the test: all training peptides against the 100 test peptides
"""
import argparse
import json
import os
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from pep_common import HERE, SUFFIX, split, have, fit_states, units, counts, rows, slow_time

LAG = 50                                     # ps; frames are 1 ps apart
HALF = 50000                                 # frames in each half
BUDGETS_NS = [0.5, 1, 2, 5, 10, 20, 50]
CLASS = {**{a: "gly" for a in "G"}, **{a: "pro" for a in "P"}, **{a: "ali" for a in "AVILM"}, **{a: "aro" for a in "FYW"},
         **{a: "pol" for a in "STCNQH"}, **{a: "pos" for a in "KR"}, **{a: "neg" for a in "DE"}, "-": "end"}
CLASSES = ["gly", "pro", "ali", "aro", "pol", "pos", "neg", "end"]


def records(names, states):
    """One record per unit and ordered pair of states: counts and exposures in each window, covariates, and the unit's chain."""
    recs, us = [], []
    for n in names:
        for u in units(n, states):
            uid = len(us); k = u["k"]
            W = {"full": counts(u["d"], k, LAG), "a": counts(u["d"], k, LAG, 0, HALF), "b": counts(u["d"], k, LAG, HALF, None)}
            for T in BUDGETS_NS:
                W[T] = counts(u["d"], k, LAG, 0, int(T * 1000))
            us.append({"pep": n, "pos": u["pos"], "res": u["res"], "tor": u["tor"], "k": k, "W": W})
            for i in range(k):
                for j in range(k):
                    if i != j:
                        recs.append({"u": uid, "pep": n, "cell": (u["res"], u["tor"], i, j), "tor": u["tor"], "i": i, "j": j,
                                     "x": {"class": features(u), "full": features(u, True)}, **{f"N{w}": W[w][i, j] for w in W}, **{f"E{w}": W[w][i].sum() for w in W}})
    return recs, us


AA = "ACDEFGHIKLMNPQRSTVWY-"


def features(u, full=False):
    """Position and the two neighbours, coded as 8 classes or (full) as the 20 residues and the chain end."""
    lv = list(AA) if full else CLASSES; code = (lambda c: c) if full else (lambda c: CLASS[c])
    x = np.zeros(4 + 2 * len(lv)); x[u["pos"] - 1] = 1
    x[4 + lv.index(code(u["left"]))] = 1; x[4 + len(lv) + lv.index(code(u["right"]))] = 1
    return x


def fit_priors(recs, alpha, feat="class"):
    """Per cell: pooled rate, and a ridge Poisson regression on the covariates (None if the cell has too few events)."""
    from sklearn.linear_model import PoissonRegressor
    cells = {}
    for r in recs:
        cells.setdefault(r["cell"], []).append(r)
    out = {}
    for c, rs in cells.items():
        N = np.array([r["Nfull"] for r in rs]); E = np.array([r["Efull"] for r in rs]); ok = E > 0
        if E.sum() == 0:
            continue
        mu = max(N.sum(), 0.5) / E.sum(); model = None             # a cell never seen to fire gets half an event
        if N.sum() >= 20 and ok.sum() >= 10 and alpha is not None:
            X = np.array([r["x"][feat] for r in rs])[ok]
            try:
                model = PoissonRegressor(alpha=alpha, max_iter=1000).fit(X, N[ok] / E[ok], sample_weight=E[ok])
            except Exception:
                model = None
        out[c] = (mu, model)
    return out


def predict(priors, recs, feat="class"):
    """Prior rate per record under the two priors (nan if the cell was not in the training set)."""
    p1 = np.full(len(recs), np.nan); p2 = np.full(len(recs), np.nan)
    for q, r in enumerate(recs):
        if r["cell"] in priors:
            mu, model = priors[r["cell"]]; p1[q] = mu
            p2[q] = float(model.predict(r["x"][feat][None])[0]) if model is not None else mu
    return p1, np.clip(p2, 1e-9, 1.0)


def nb_loglik(a, N, m):
    return np.sum(gammaln(N + a) - gammaln(a) - gammaln(N + 1) + a * np.log(a / (a + m)) + N * np.log(m / (a + m)))


def fit_shape(N, m):
    """Gamma shape a maximising the negative-binomial likelihood of counts N with means m (capped at 1e4, i.e. Poisson)."""
    ok = (m > 0) & np.isfinite(m); N, m = N[ok], m[ok]
    r = minimize_scalar(lambda la: -nb_loglik(np.exp(la), N, m), bounds=(np.log(1e-2), np.log(1e4)), method="bounded")
    return float(np.exp(r.x))


def deviance(N, m):
    m = np.maximum(m, 1e-300)
    return 2 * (np.where(N > 0, N * np.log(np.maximum(N, 1e-300) / m), 0.0) - (N - m))


def folds(peps, k=5):
    order = sorted(set(peps)); rs = np.random.default_rng(0); rs.shuffle(order)
    return {p: q % k for q, p in enumerate(order)}


def oof(recs, alpha, feat="class"):
    """Out-of-fold prior rates for the training records (5 folds by peptide)."""
    f = folds([r["pep"] for r in recs]); p1 = np.zeros(len(recs)); p2 = np.zeros(len(recs))
    for k in range(5):
        tr = [r for r in recs if f[r["pep"]] != k]; te = [q for q, r in enumerate(recs) if f[r["pep"]] == k]
        a, b = predict(fit_priors(tr, alpha, feat), [recs[q] for q in te], feat); p1[te], p2[te] = a, b
    return p1, p2


def unit_time(us, recs, rate, uid):
    """Slowest relaxation time of unit uid from per-record rates (nan entries leave the row undefined)."""
    k = us[uid]["k"]; T = np.zeros((k, k))
    for q in us[uid]["recs"]:
        T[recs[q]["i"], recs[q]["j"]] = rate[q]
    for i in range(k):
        T[i, i] = 1 - T[i].sum() if np.isfinite(T[i].sum()) and T[i].sum() < 1 else np.nan
    return slow_time(T, LAG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", action="store_true"); a = ap.parse_args()
    train = have(split("4AA_train.csv"))
    if a.dev:
        test = train[::5]; train = [n for n in train if n not in set(test)]; tag = "dev"
    else:
        test = have(split("4AA_test.csv")); tag = "test"
    print(f"{len(train)} training peptides, {len(test)} {'held-out training' if a.dev else 'test'} peptides, lag {LAG} ps")
    states = fit_states(train)
    R, U = records(train, states); Rt, Ut = records(test, states)
    for q, r in enumerate(Rt):
        Ut[r["u"]].setdefault("recs", []).append(q)
    tors = sorted({r["tor"] for r in R})
    N = np.array([r["Nfull"] for r in R]); E = np.array([r["Efull"] for r in R]); tor = np.array([r["tor"] for r in R])

    # context prior: neighbour coding and ridge penalty with the lowest out-of-fold deviance on the training peptides, per torsion
    import warnings; warnings.filterwarnings("ignore")
    p2 = np.zeros(len(R)); cfg = {}; best = {t: np.inf for t in tors}
    print("  out-of-fold deviance on the training peptides, per torsion (type prior first):")
    for feat in ("class", "full"):
        for alpha in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
            p1, cand = oof(R, alpha, feat); dev = {t: float(np.nansum(deviance(N, cand * E)[tor == t])) for t in tors}
            print(f"    {feat:5s} ridge {alpha:7.0e}: " + "  ".join(f"{t} {dev[t]:.0f}" for t in tors))
            for t in tors:
                if dev[t] < best[t]:
                    best[t] = dev[t]; cfg[t] = (feat, alpha); p2[tor == t] = cand[tor == t]
    print("    type prior:          " + "  ".join(f"{t} {np.nansum(deviance(N, p1 * E)[tor == t]):.0f}" for t in tors))
    print("    chosen: " + "  ".join(f"{t} {cfg[t][0]}/{cfg[t][1]:.0e}" for t in tors))

    print("\nTraining peptides. Events per unit-transition in 100 ns, and the prior strength a (events the prior is worth):")
    # within one trajectory: do the two halves agree as well as Poisson counts with one rate would? c = 1 if they do.
    Na = np.array([r["Na"] for r in R]); Nb = np.array([r["Nb"] for r in R]); Ea = np.array([r["Ea"] for r in R]); Eb = np.array([r["Eb"] for r in R])
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = (Na - (Na + Nb) * Ea / (Ea + Eb)) ** 2 / ((Na + Nb) * Ea * Eb / (Ea + Eb) ** 2)
    clus = {t: max(1.0, float(np.mean(chi[(tor == t) & (Na + Nb >= 5) & (Ea > 0) & (Eb > 0)]))) for t in tors}
    shape = {}; res = {"tag": tag, "n_train": len(train), "n_test": len(test), "lag_ps": LAG, "config": {t: list(cfg[t]) for t in tors}, "train": {}, "test": {}}
    print("  torsion  transitions   events: median, share with 0, share under 10   clustering c     a, type prior    a, context prior")
    for t in tors:
        s = (tor == t) & (E > 0) & np.isfinite(p1); c = clus[t]
        shape[t] = (fit_shape(N[s] / c, p1[s] * E[s] / c), fit_shape(N[s] / c, p2[s] * E[s] / c))
        print(f"  {t:7s} {s.sum():8d}      {np.median(N[s]):8.0f} {np.mean(N[s] == 0):10.2f} {np.mean(N[s] < 10):14.2f} {c:14.2f} {shape[t][0]:18.1f} {shape[t][1]:18.1f}")
        res["train"][t] = {"n": int(s.sum()), "median_events": float(np.median(N[s])), "share_zero": float(np.mean(N[s] == 0)), "clustering": c, "a_type": shape[t][0], "a_context": shape[t][1]}

    q1 = np.full(len(Rt), np.nan); q2 = np.full(len(Rt), np.nan); tort = np.array([r["tor"] for r in Rt])
    for feat, alpha in sorted(set(cfg.values())):
        a1, a2 = predict(fit_priors(R, alpha, feat), Rt, feat); q1 = a1
        for t in tors:
            if cfg[t] == (feat, alpha):
                q2[tort == t] = a2[tort == t]
    Nt = {w: np.array([r[f"N{w}"] for r in Rt]) for w in ["a", "b"] + BUDGETS_NS}; Et = {w: np.array([r[f"E{w}"] for r in Rt]) for w in ["a", "b"] + BUDGETS_NS}
    known = np.isfinite(q1)
    print(f"\nHeld-out peptides: {len(Rt)} unit-transitions, {np.mean(~known):.3f} in cells the training set does not contain (left out)")

    print("\nCalibration of the priors on the held-out peptides, full 100 ns: observed events / predicted events")
    Nf = np.array([r["Nfull"] for r in Rt]); Ef = np.array([r["Efull"] for r in Rt])
    for t in tors:
        s = (tort == t) & known & (Ef > 0)
        if s.sum() == 0:
            continue
        line = f"  {t:5s} total: type {Nf[s].sum() / (q1[s] * Ef[s]).sum():.2f}, context {Nf[s].sum() / (q2[s] * Ef[s]).sum():.2f};  by predicted count (context prior), observed/predicted in quartiles:"
        m = q2[s] * Ef[s]; o = np.argsort(m); parts = np.array_split(o, 4)
        print(line + "  ".join(f"{Nf[s][p].sum() / m[p].sum():.2f} (pred {m[p].mean():.1f})" for p in parts))
        res["test"].setdefault(t, {})["calibration_type"] = float(Nf[s].sum() / (q1[s] * Ef[s]).sum()); res["test"][t]["calibration_context"] = float(Nf[s].sum() / (q2[s] * Ef[s]).sum())
        res["test"][t]["a_type_on_test"] = fit_shape(Nf[s] / clus[t], q1[s] * Ef[s] / clus[t]); res["test"][t]["a_context_on_test"] = fit_shape(Nf[s] / clus[t], q2[s] * Ef[s] / clus[t])
        print(f"        prior strength a re-estimated on the held-out peptides: type {res['test'][t]['a_type_on_test']:.1f}, context {res['test'][t]['a_context_on_test']:.1f}")

    print("\nMean Poisson deviance of the second-half counts per unit-transition (lower is better). Estimators see the first T ns only.")
    print("Transitions whose start state was visited in the first T ns and in the second half; 'cov' = share of second-half events they hold.")
    methods = ["counts", "prior:type", "prior:context", "shrunk:type", "shrunk:context"]
    rates = {}
    for T in BUDGETS_NS:
        N1, E1 = Nt[T], Et[T]
        with np.errstate(divide="ignore", invalid="ignore"):
            at = np.array([shape[t][0] for t in tort]); ac = np.array([shape[t][1] for t in tort]); cc = np.array([clus[t] for t in tort])
            rates[T] = {"counts": np.where(E1 > 0, (N1 + 0.5) / E1, np.nan), "prior:type": q1, "prior:context": q2,
                        "shrunk:type": (N1 / cc + at) / (E1 / cc + at / q1), "shrunk:context": (N1 / cc + ac) / (E1 / cc + ac / q2)}
    for t in tors:
        print(f"  {t}:   T (ns)    n   cov   " + "  ".join(f"{m:>14s}" for m in methods))
        for T in BUDGETS_NS:
            s = (tort == t) & known & (Et[T] > 0) & (Et["b"] > 0)
            if s.sum() == 0:
                continue
            cov = Nt["b"][s].sum() / max(Nt["b"][(tort == t) & known].sum(), 1)
            d = {m: float(np.mean(deviance(Nt["b"][s], np.minimum(rates[T][m][s], 1.0) * Et["b"][s]))) for m in methods}
            print(f"        {T:6.1f} {s.sum():5d} {cov:5.2f}   " + "  ".join(f"{d[m]:14.2f}" for m in methods))
            res["test"].setdefault(t, {}).setdefault("deviance", {})[str(T)] = {"n": int(s.sum()), "coverage": float(cov), **d}

    print("\nSlowest relaxation time of a unit: median |log(estimate / second-half value)| over units whose second half has every state")
    print("visited and at least 20 transitions. 'defined' = share of those units for which per-peptide counts give a value at all.")
    ref = np.array([slow_time(rows(u["W"]["b"]), LAG) if (u["W"]["b"].sum(1) > 0).all() and u["W"]["b"].sum() - np.trace(u["W"]["b"]) >= 20 else np.nan for u in Ut])
    utor = np.array([u["tor"] for u in Ut]); uknown = np.array([all(known[q] for q in u.get("recs", [])) for u in Ut])
    for t in tors:
        sel = np.flatnonzero((utor == t) & np.isfinite(ref) & uknown); tot = int(((utor == t) & uknown).sum())
        print(f"  {t}: {len(sel)} of {tot} units have a reference;  T (ns)  defined   " + "  ".join(f"{m:>14s}" for m in methods))
        if len(sel) < 5:
            continue
        for T in BUDGETS_NS:
            est = {m: np.array([unit_time(Ut, Rt, rates[T][m], u) for u in sel]) for m in methods}
            okc = np.isfinite(est["counts"])
            err = {m: float(np.nanmedian(np.abs(np.log(est[m][okc] / ref[sel][okc])))) if okc.sum() >= 5 else np.nan for m in methods}
            print(f"                                               {T:6.1f} {okc.mean():7.2f}   " + "  ".join(f"{err[m]:14.2f}" for m in methods))
            res["test"].setdefault(t, {}).setdefault("time_error", {})[str(T)] = {"n_ref": int(len(sel)), "defined": float(okc.mean()), **err}
            allerr = {m: float(np.nanmedian(np.abs(np.log(est[m] / ref[sel])))) for m in methods if m != "counts"}
            res["test"][t]["time_error"][str(T)]["all_units"] = allerr
    os.makedirs(f"{HERE}/exp18_runs{SUFFIX}", exist_ok=True)
    json.dump(res, open(f"{HERE}/exp18_runs{SUFFIX}/{tag}.json", "w"), indent=1)
    print(f"\nwrote exp18_runs{SUFFIX}/{tag}.json")
