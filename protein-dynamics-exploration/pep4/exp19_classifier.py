"""Exp 19: counted priors against learned next-state classifiers, on unseen peptides.

Same data, units, states and lag as Exp 18. Four predictors of the transition probabilities of a
test peptide's units, none of which sees any MD outcome of that peptide:

  type prior, context prior   the counted priors of Exp 18 (settings taken from exp18_runs/test.json);
  classifier, context         a network on the same information as the context prior (residue,
                              torsion, current state, position, both neighbours), trained by
                              cross-entropy on the training peptides' transitions;
  classifier, structure       a network on the peptide's sequence and its current conformation (all
                              torsions and their states), predicting the next state of every unit:
                              the kind of layer ProtWorld uses. It is evaluated along the test
                              peptide's own MD frames (it sees each frame, not what follows);
  structure classifier, anchored   the same network, with each unit's transition probabilities
                              rescaled so that their sum over the frames equals the context prior's
                              expected count: the classifier decides when, the counted prior how often.

Training: the 400 training peptides; every tenth is held out for early stopping (the counted
priors use all 400 and cross-validate inside them). Five seeds per classifier. Each classifier is
reported at the checkpoint with the lowest held-out cross-entropy and at the end of training.

Scores on the 100 test peptides, per torsion: observed / predicted events; mean Poisson deviance of
the observed counts in 100 ns; the Gamma shape a of Exp 18 re-fitted on the test peptides (how many
independent events the predictor is worth); cross-entropy per step; and, for units with a reference,
the error of the slowest relaxation time (rates from the first 50 ns, reference from the second).

  python exp19_classifier.py --dev     # training and held-out training peptides only; prints the training curves
  python exp19_classifier.py           # the test
"""
import argparse
import json
import os
import time
import numpy as np
import torch
from pep_common import HERE, SUFFIX, split, have, fit_states, load, assign, slow_time, rows
from exp18_pooling import records, fit_priors, predict, deviance, fit_shape, LAG

TORS = ["phi", "psi", "chi1", "chi2", "chi3", "chi4"]; NS = 24; AA = "ACDEFGHIKLMNPQRSTVWY"
THREE = dict(zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(), "ARNDCQEGHILKMFPSTWYV"))
torch.set_num_threads(8)


def build(names, states):
    """Chain sampled every LAG ps: angles (peptides, frames, 24 slots; nan if absent), states (-1 if absent), states per slot."""
    F = 100000 // LAG; ang = np.full((len(names), F, NS), np.nan, np.float32); st = np.full((len(names), F, NS), -1, np.int8); k = np.zeros((len(names), NS), np.int8)
    for n, name in enumerate(names):
        a, labs = load(name)
        for j, (p, r, t) in enumerate(labs):
            s = (p - 1) * 6 + TORS.index(t); b = states.get((r, t), {"bounds": []})["bounds"]
            ang[n, :, s] = a[::LAG, j]; st[n, :, s] = assign(a[:, j], states.get((r, t)), LAG); k[n, s] = max(1, len(b))
    seq = np.array([[AA.index(c) for c in name] for name in names])
    return {"names": names, "ang": ang, "st": st, "k": k, "seq": seq}


def features(D, K):
    """Structure classifier input per frame: sequence, sin/cos/present per torsion slot, current state per slot."""
    n, F, _ = D["ang"].shape; a = np.nan_to_num(D["ang"]); pres = np.isfinite(D["ang"]).astype(np.float32)
    s1 = np.zeros((n, F, NS, K), np.float32); idx = np.clip(D["st"], 0, K - 1).astype(np.int64)
    np.put_along_axis(s1, idx[..., None], 1.0, -1); s1 *= (D["st"] >= 0)[..., None]
    q1 = np.zeros((n, 4, 20), np.float32); np.put_along_axis(q1, D["seq"][..., None], 1.0, -1)
    x = np.concatenate([np.broadcast_to(q1.reshape(n, 1, 80), (n, F, 80)), np.sin(a) * pres, np.cos(a) * pres, pres, s1.reshape(n, F, NS * K)], -1)
    return torch.from_numpy(np.ascontiguousarray(x))


def mlp(d_in, d_out, width=256, dropout=0.0):
    D = lambda: torch.nn.Dropout(dropout)
    return torch.nn.Sequential(torch.nn.Linear(d_in, width), torch.nn.SiLU(), D(), torch.nn.Linear(width, width), torch.nn.SiLU(), D(),
                               torch.nn.Linear(width, width), torch.nn.SiLU(), D(), torch.nn.Linear(width, d_out))


def train_structure(Dtr, Dva, K, seed, steps, every, log, width=256, dropout=0.0, wd=0.0, feat=None):
    torch.manual_seed(seed); rs = np.random.default_rng(seed); feat = feat or features
    Xtr, Xva = feat(Dtr, K), feat(Dva, K)
    ytr, yva = torch.from_numpy(Dtr["st"].astype(np.int64)), torch.from_numpy(Dva["st"].astype(np.int64))
    ktr, kva = torch.from_numpy(Dtr["k"].astype(np.int64)), torch.from_numpy(Dva["k"].astype(np.int64))
    net = mlp(Xtr.shape[-1], NS * K, width, dropout); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=wd)
    n, F = Xtr.shape[:2]; ar = torch.arange(K)

    def loss_of(X, y, k, pi, ti):
        logit = net(X[pi, ti]).view(-1, NS, K).masked_fill(ar[None, None] >= k[pi][:, :, None].clamp(min=1), -1e9)
        tgt = y[pi, ti + 1]; m = (k[pi] >= 2)
        l = torch.nn.functional.cross_entropy(logit[m], tgt[m], reduction="sum")
        return l, m.sum()
    best = (np.inf, None, 0); curve = []; t0 = time.time()
    for step in range(1, steps + 1):
        pi = torch.from_numpy(rs.integers(n, size=4096)); ti = torch.from_numpy(rs.integers(F - 1, size=4096))
        l, c = loss_of(Xtr, ytr, ktr, pi, ti); opt.zero_grad(); (l / c).backward(); opt.step()
        if step % every == 0:
            net.eval()
            with torch.no_grad():
                tot, cnt = 0.0, 0
                for p in range(Xva.shape[0]):
                    l, c = loss_of(Xva, yva, kva, torch.full((F - 1,), p), torch.arange(F - 1)); tot += float(l); cnt += int(c)
            net.train(); v = tot / cnt; curve.append((step, v))
            if v < best[0]:
                best = (v, {a: b.clone() for a, b in net.state_dict().items()}, step)
            if log:
                print(f"      structure seed {seed} step {step:6d} held-out cross-entropy {v:.5f}  ({time.time() - t0:.0f}s)", flush=True)
    final = {a: b.clone() for a, b in net.state_dict().items()}
    return net, best, final, curve


def probs_structure(net, sd, D, K):
    """Next-state probabilities along the chain: (peptides, frames - 1, slots, K)."""
    net.load_state_dict(sd); net.eval(); X = features(D, K); k = torch.from_numpy(D["k"].astype(np.int64)); ar = torch.arange(K); out = []
    with torch.no_grad():
        for p in range(X.shape[0]):
            logit = net(X[p, :-1]).view(-1, NS, K).masked_fill(ar[None, None] >= k[p][None, :, None].clamp(min=1), -1e9)
            out.append(torch.softmax(logit, -1).numpy())
    return np.stack(out)


def context_rows(recs, us, K):
    """One row per (unit, start state): the context and the counts to every state, from the full trajectory."""
    X, Y, key = [], [], []
    for uid, u in enumerate(us):
        C = u["W"]["full"]
        for i in range(u["k"]):
            x = np.zeros(20 + 6 + K); x[AA.index(THREE[u["res"]])] = 1; x[20 + TORS.index(u["tor"])] = 1; x[26 + i] = 1
            X.append(np.concatenate([x, u["xfull"]])); y = np.zeros(K); y[:u["k"]] = C[i]; Y.append(y); key.append((uid, i))
    return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(Y), dtype=torch.float32), key


def train_context(Xtr, Ytr, ktr, Xva, Yva, kva, K, seed, steps, every, log):
    torch.manual_seed(seed); net = mlp(Xtr.shape[1], K); opt = torch.optim.Adam(net.parameters(), 1e-3); ar = torch.arange(K)

    def loss_of(X, Y, k):
        lp = torch.log_softmax(net(X).masked_fill(ar[None] >= k[:, None], -1e9), -1)
        return -(Y * lp.masked_fill(ar[None] >= k[:, None], 0.0)).sum() / Y.sum()
    best = (np.inf, None, 0); curve = []
    for step in range(1, steps + 1):
        l = loss_of(Xtr, Ytr, ktr); opt.zero_grad(); l.backward(); opt.step()
        if step % every == 0:
            with torch.no_grad():
                v = float(loss_of(Xva, Yva, kva))
            curve.append((step, v))
            if v < best[0]:
                best = (v, {a: b.clone() for a, b in net.state_dict().items()}, step)
            if log:
                print(f"      context seed {seed} step {step:6d} held-out cross-entropy {v:.5f}", flush=True)
    return net, best, {a: b.clone() for a, b in net.state_dict().items()}, curve


def probs_context(net, sd, X, k, K):
    net.load_state_dict(sd); ar = torch.arange(K)
    with torch.no_grad():
        return torch.softmax(net(X).masked_fill(ar[None] >= k[:, None], -1e9), -1).numpy()


def attach(recs, us):
    """Give every unit the indices of its records and its neighbour coding."""
    for u in us:
        u["recs"] = []; u["xfull"] = None
    for q, r in enumerate(recs):
        us[r["u"]]["recs"].append(q)
        if us[r["u"]]["xfull"] is None:
            us[r["u"]]["xfull"] = r["x"]["full"]


def score(name, recs, us, D, m_full, rate_a, ce, clus, out, quiet=False):
    """m_full: predicted events per record in 100 ns. rate_a: per-record rate for the slow-time comparison. ce: cross-entropy per step by torsion."""
    N = np.array([r["Nfull"] for r in recs]); E = np.array([r["Efull"] for r in recs]); tor = np.array([r["tor"] for r in recs]); res = {}
    utor = np.array([u["tor"] for u in us])
    ref = np.array([slow_time(rows(u["W"]["b"]), LAG) if (u["W"]["b"].sum(1) > 0).all() and u["W"]["b"].sum() - np.trace(u["W"]["b"]) >= 20 else np.nan for u in us])
    for t in sorted(set(tor)):
        s = (tor == t) & (E > 0) & np.isfinite(m_full) & (m_full > 0); c = clus[t]
        o = np.argsort(m_full[s]); lo, hi = o[:len(o) // 4], o[-(len(o) // 4):]
        d = {"obs_over_pred": float(N[s].sum() / m_full[s].sum()), "deviance": float(np.mean(deviance(N[s], m_full[s]))),
             "a": fit_shape(N[s] / c, m_full[s] / c), "ce": float(ce[t]) if ce is not None and t in ce else np.nan,
             "q_low": float(N[s][lo].sum() / m_full[s][lo].sum()), "q_high": float(N[s][hi].sum() / m_full[s][hi].sum())}
        sel = np.flatnonzero((utor == t) & np.isfinite(ref)); est = []
        for u in sel:
            k = us[u]["k"]; T = np.zeros((k, k))
            for q in us[u]["recs"]:
                T[recs[q]["i"], recs[q]["j"]] = rate_a[q]
            for i in range(k):
                T[i, i] = 1 - T[i].sum() if np.isfinite(T[i].sum()) and T[i].sum() < 1 else np.nan
            est.append(slow_time(T, LAG))
        d["time_error"] = float(np.nanmedian(np.abs(np.log(np.array(est) / ref[sel])))) if len(sel) >= 5 else np.nan; d["n_ref"] = int(len(sel))
        res[t] = d
    out[name] = res
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", action="store_true"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--cstep", type=int, default=3000)
    ap.add_argument("--width", type=int, default=256); ap.add_argument("--dropout", type=float, default=0.3); ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--tune", action="store_true", help="train the structure classifier only and print its held-out curve"); a = ap.parse_args()
    train = have(split("4AA_train.csv")); test = have(split("4AA_test.csv")); states = fit_states(train)
    K = max(len(s["bounds"]) for s in states.values())
    val = train[::10]; fit = [n for n in train if n not in set(val)]
    ev_names = val if a.dev else test; tag = "dev" if a.dev else "test"
    print(f"{len(fit)} peptides to fit, {len(val)} for early stopping, evaluated on {len(ev_names)} {'held-out training' if a.dev else 'test'} peptides; up to {K} states per unit")
    if a.tune:
        net, best, final, curve = train_structure(build(fit, states), build(val, states), K, 0, a.steps, 500, False, a.width, a.dropout, a.wd)
        print(f"width {a.width} dropout {a.dropout} weight decay {a.wd}: best held-out cross-entropy {best[0]:.5f} at step {best[2]}; curve " + " ".join(f"{v:.4f}" for _, v in curve)); raise SystemExit
    cfg18 = json.load(open(f"{HERE}/exp18_runs{SUFFIX}/test.json")); cfg = {t: tuple(v) for t, v in cfg18["config"].items()}; clus = {t: v["clustering"] for t, v in cfg18["train"].items()}

    # counted priors (in --dev they are fitted without the held-out peptides, so that the comparison there is fair too)
    prior_names = fit if a.dev else train
    R, U = records(prior_names, states); Rt, Ut = records(ev_names, states); attach(Rt, Ut)
    tort = np.array([r["tor"] for r in Rt]); q1 = np.full(len(Rt), np.nan); q2 = np.full(len(Rt), np.nan)
    import warnings; warnings.filterwarnings("ignore")
    for feat, alpha in sorted(set(cfg.values())):
        a1, a2 = predict(fit_priors(R, alpha, feat), Rt, feat); q1 = a1
        for t in cfg:
            if cfg[t] == (feat, alpha):
                q2[tort == t] = a2[tort == t]
    Ef = np.array([r["Efull"] for r in Rt]); Nf = np.array([r["Nfull"] for r in Rt])

    def ce_counts(rate):                      # cross-entropy per step of a per-record rate, by torsion (diagonal = 1 - sum of the row)
        out = {}
        for t in sorted(set(tort)):
            tot, cnt = 0.0, 0.0
            for u in Ut:
                if u["tor"] != t:
                    continue
                C = u["W"]["full"]; P = np.zeros_like(C)
                for q in u["recs"]:
                    P[Rt[q]["i"], Rt[q]["j"]] = rate[q]
                for i in range(u["k"]):
                    P[i, i] = max(1 - P[i].sum(), 1e-12)
                ok = C > 0
                if not np.isfinite(P[ok]).all():
                    continue
                tot -= (C[ok] * np.log(np.maximum(P[ok], 1e-12))).sum(); cnt += C.sum()
            out[t] = tot / max(cnt, 1)
        return out
    out = {}
    score("type prior", Rt, Ut, None, q1 * Ef, q1, ce_counts(q1), clus, out); score("context prior", Rt, Ut, None, q2 * Ef, q2, ce_counts(q2), clus, out)

    # context classifier: rows of counts
    Rf, Uf = records(fit, states); attach(Rf, Uf); Rv, Uv = records(val, states); attach(Rv, Uv)
    Xf, Yf, _ = context_rows(Rf, Uf, K); Xv, Yv, _ = context_rows(Rv, Uv, K); Xe, Ye, keye = context_rows(Rt, Ut, K)
    kf = torch.tensor([u["k"] for u in Uf for _ in range(u["k"])]); kv = torch.tensor([u["k"] for u in Uv for _ in range(u["k"])]); ke = torch.tensor([u["k"] for u in Ut for _ in range(u["k"])])
    row = {key: n for n, key in enumerate(keye)}
    # structure classifier: frames
    Df, Dv, De = build(fit, states), build(val, states), build(ev_names, states)
    pidx = {n: q for q, n in enumerate(ev_names)}; half = De["st"].shape[1] // 2

    for seed in range(a.seeds):
        net, best, final, curve = train_context(Xf, Yf, kf, Xv, Yv, kv, K, seed, a.cstep, 100, a.dev and seed == 0)
        for which, sd in (("best", best[1]), ("final", final)):
            P = probs_context(net, sd, Xe, ke, K); rate = np.array([P[row[(r["u"], r["i"])], r["j"]] for r in Rt])
            score(f"classifier, context | {which} | seed {seed}", Rt, Ut, None, rate * Ef, rate, ce_counts(rate), clus, out)
        print(f"  context classifier seed {seed}: best held-out step {best[2]} of {a.cstep} ({best[0]:.5f}; final {curve[-1][1]:.5f})", flush=True)
        net, best, final, curve = train_structure(Df, Dv, K, seed, a.steps, 500, a.dev and seed == 0, a.width, a.dropout, a.wd)
        for which, sd in (("best", best[1]), ("final", final)):
            P = probs_structure(net, sd, De, K)                      # (peptides, frames - 1, slots, K)
            m = np.zeros(len(Rt)); rate = np.full(len(Rt), np.nan); ce = {}; cen = {}
            for q, r in enumerate(Rt):
                u = Ut[r["u"]]; p = pidx[u["pep"]]; s = (u["pos"] - 1) * 6 + TORS.index(u["tor"]); st = De["st"][p, :-1, s]
                m[q] = P[p, st == r["i"], s, r["j"]].sum(); sa = st[:half - 1] == r["i"]
                rate[q] = P[p, :half - 1][sa, s, r["j"]].mean() if sa.any() else np.nan
            for u in Ut:                                             # cross-entropy per step along the chain
                p = pidx[u["pep"]]; s = (u["pos"] - 1) * 6 + TORS.index(u["tor"]); nxt = De["st"][p, 1:, s].astype(int)
                lp = np.log(np.maximum(P[p, np.arange(len(nxt)), s, nxt], 1e-12)); ce[u["tor"]] = ce.get(u["tor"], 0) - lp.sum(); cen[u["tor"]] = cen.get(u["tor"], 0) + len(nxt)
            score(f"classifier, structure | {which} | seed {seed}", Rt, Ut, None, m, rate, {t: ce[t] / cen[t] for t in ce}, clus, out)
            if which == "best":
                # anchored: keep how the classifier spreads a transition over the frames, but rescale each unit's transition
                # so that its expected number of events equals the counted context prior's
                m2 = np.zeros(len(Rt)); rate2 = np.full(len(Rt), np.nan); ce2 = {}
                for u in Ut:
                    pp = pidx[u["pep"]]; s = (u["pos"] - 1) * 6 + TORS.index(u["tor"]); st = De["st"][pp, :-1, s].astype(int); nxt = De["st"][pp, 1:, s].astype(int)
                    Q = P[pp, :, s, :u["k"]].copy()
                    for q in u["recs"]:
                        i, j = Rt[q]["i"], Rt[q]["j"]; sel = st == i
                        if sel.any() and Q[sel, j].sum() > 0:
                            Q[sel, j] *= q2[q] * sel.sum() / Q[sel, j].sum()
                    off = Q.copy(); off[np.arange(len(st)), st] = 0; tot = off.sum(1, keepdims=True); off *= np.minimum(1.0, 0.999 / np.maximum(tot, 1e-12))
                    Q = off; Q[np.arange(len(st)), st] = 1 - off.sum(1)
                    for q in u["recs"]:
                        i, j = Rt[q]["i"], Rt[q]["j"]; sel = st == i; m2[q] = Q[sel, j].sum(); sa = sel[:half - 1]
                        rate2[q] = Q[:half - 1][sa, j].mean() if sa.any() else np.nan
                    ce2[u["tor"]] = ce2.get(u["tor"], 0) - np.log(np.maximum(Q[np.arange(len(nxt)), nxt], 1e-12)).sum()
                score(f"classifier, structure, anchored | best | seed {seed}", Rt, Ut, None, m2, rate2, {t: ce2[t] / cen[t] for t in ce2}, clus, out)
        print(f"  structure classifier seed {seed}: best held-out step {best[2]} of {a.steps} ({best[0]:.5f}; final {curve[-1][1]:.5f})", flush=True)
        out.setdefault("curves", {})[f"structure seed {seed}"] = curve

    os.makedirs(f"{HERE}/exp19_runs{SUFFIX}", exist_ok=True); json.dump(out, open(f"{HERE}/exp19_runs{SUFFIX}/{tag}.json", "w"), indent=1)
    cols = [("obs_over_pred", "obs/pred"), ("q_low", "rarest quarter"), ("q_high", "commonest quarter"), ("deviance", "deviance"), ("a", "worth (events)"), ("ce", "cross-entropy"), ("time_error", "slow-time error")]
    cell = lambda x: f"{np.mean(x):.3g} ({np.min(x):.3g}-{np.max(x):.3g})".rjust(24)
    for t in sorted(set(tort)):
        print(f"\n{t}  ({int(((tort == t) & (Ef > 0)).sum())} unit-transitions, {int(Nf[tort == t].sum())} events, {out['type prior'][t]['n_ref']} units with a reference time)")
        print(f"  {'predictor':38s}" + "".join(f"{c[1]:>24s}" for c in cols) + "     mean (lowest-highest seed)")
        for name in ("type prior", "context prior"):
            print(f"  {name:38s}" + "".join(f"{out[name][t][c[0]]:24.3g}" for c in cols))
        for kind in ("classifier, context", "classifier, structure"):
            for which in ("best", "final"):
                v = {c[0]: np.array([out[f"{kind} | {which} | seed {s}"][t][c[0]] for s in range(a.seeds)]) for c in cols}
                print(f"  {kind + ', ' + ('early-stopped' if which == 'best' else 'end of training'):38s}" + "".join(cell(v[c[0]]) for c in cols))
        v = {c[0]: np.array([out[f"classifier, structure, anchored | best | seed {s}"][t][c[0]] for s in range(a.seeds)]) for c in cols}
        print(f"  {'structure classifier, anchored':38s}" + "".join(cell(v[c[0]]) for c in cols))
    print(f"\nwrote exp19_runs{SUFFIX}/{tag}.json")
