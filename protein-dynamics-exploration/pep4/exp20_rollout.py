"""Exp 20: the kinetic layers of Exp 19 in closed loop (rollouts), on unseen peptides.

Exp 19 scored the layers along MD frames. Here each layer drives a trajectory: the layer picks the
next state of every unit from the current frame, a generator draws the next frame given the states,
and the layer sees only that generated frame. Every rollout starts at the first MD frame of the
test peptide and runs 100 ns in 50 ps steps, like the MD it is compared with.

Layers
  context prior          the counted prior of Exp 18: every unit is an independent Markov chain;
  structure classifier   the network of Exp 19 (sequence and current conformation);
  anchored classifier    the same network; for every unit and transition its probabilities are
                         multiplied by a factor chosen so that their mean over the frames the
                         rollout itself generates equals the context prior's rate. The factors are
                         set in a calibration rollout and then frozen. No MD of the peptide is used.
  ..., long lag          MD has memory at 50 ps (Exp 21), so a rollout that reproduces the
                         50 ps rates relaxes too fast. Here the target rates of a unit are the
                         context prior's 50 ps rates times one factor, chosen so that the unit's
                         slowest relaxation time equals that of the context prior fitted to
                         transitions at a lag of 500 ps (same pooled model, training peptides only).

Generators (how a frame is drawn once the states are chosen)
  pooled                 each residue's torsions are drawn together from training-peptide frames of
                         the same residue type and chain position (first, middle, last) in the same
                         states: nothing from the test peptide;
  own                    the same, from the test peptide's own MD frames: the within-state
                         distribution is then right by construction, which isolates the layer.

Read-outs, the same code for MD and rollouts
  events                 transitions per 100 ns of every unit at 50 ps and at 500 ps lag, MD against
                         the mean over replicas;
  unit time              slowest relaxation time of a unit at lag 50 ps and at lag 500 ps, against
                         the second 50 ns of MD (units with at least 20 transitions there; at 500 ps
                         only units whose time at 50 ps over the whole 100 ns is at least 250 ps). A rollout is
                         read in 50 ns pieces, one per replica and half, and the logs are averaged;
  peptide time           slowest timescale through TICA and a Markov model on torsion features
                         (cluster/kinetics_ratio.py: states fitted on the first 50 ns of MD, the
                         second 50 ns scored, equal lengths), rollout / MD.

  python exp20_rollout.py --dev     # held-out training peptides
  python exp20_rollout.py           # the test
"""
import argparse
import json
import os
import sys
import time
import types
import warnings
import numpy as np
import torch
from pep_common import HERE, DATA, SUFFIX, split, have, fit_states, load, assign, slow_time, rows
import exp18_pooling
from exp18_pooling import records, fit_priors, predict, deviance, LAG
from exp19_classifier import mlp, train_structure, TORS, NS, AA
sys.path.insert(0, os.path.join(HERE, "..", "cluster"))
from kinetics_ratio import analyse

torch.set_num_threads(8)
THREE1 = dict(zip("ARNDCQEGHILKMFPSTWYV", "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()))


def frames(names, states, stride, data=None, F=None):
    """Angles (peptides, frames, 24 slots; nan if absent), states (-1 if absent) and states per slot, every `stride` frames (1 ps apart in the MD files)."""
    F = F or 100000 // stride; ang = np.full((len(names), F, NS), np.nan, np.float32); st = np.full((len(names), F, NS), -1, np.int8); k = np.zeros((len(names), NS), np.int8)
    for n, name in enumerate(names):
        a, labs = load(name, data)
        for j, (p, r, t) in enumerate(labs):
            s = (p - 1) * 6 + TORS.index(t); b = states.get((r, t), {"bounds": []})["bounds"]
            ang[n, :, s] = a[::stride, j][:F]; st[n, :, s] = assign(a[:, j], states.get((r, t)), stride)[:F]; k[n, s] = max(1, len(b))
    return {"names": names, "ang": ang, "st": st, "k": k, "seq": np.array([[AA.index(c) for c in name] for name in names])}


class Generator:
    """Draws a residue's six torsions given the states of its units, from stored frames of residues with the same table id."""

    def __init__(self, D, tid, K):
        n, F, _ = D["ang"].shape; A = D["ang"].reshape(n, F, 4, 6); S = np.clip(D["st"].reshape(n, F, 4, 6), 0, None).astype(np.int64)
        self.pw = K ** np.arange(6); self.K = K; nt = int(tid.max()) + 1; NC = K ** 6
        T = np.broadcast_to(tid[:, None, :], (n, F, 4))
        flat = (T * NC + (S * self.pw).sum(-1)).ravel(); order = np.argsort(flat, kind="stable")
        self.big = A.reshape(-1, 6)[order]; c = np.bincount(flat, minlength=nt * NC); self.count = c.reshape(nt, NC); self.start = (np.cumsum(c) - c).reshape(nt, NC)
        # fallback when the residue's combination of states was never seen: each torsion on its own
        f2 = ((T[..., None] * 6 + np.arange(6)) * K + S).ravel(); ok = np.isfinite(A.ravel()); f2, v = f2[ok], A.ravel()[ok]; order = np.argsort(f2, kind="stable")
        self.fbig = v[order]; c = np.bincount(f2, minlength=nt * 6 * K); self.fcount = c.reshape(nt, 6, K); self.fstart = (np.cumsum(c) - c).reshape(nt, 6, K)
        self.misses = 0; self.draws = 0

    def sample(self, tid, s, pres, centre, rs):
        """tid (rows, 4); s (rows, 24) states; pres (rows, 24); centre (rows, 24, K) last-resort angles. Returns angles (rows, 24)."""
        R = len(s); S = np.clip(s.reshape(R, 4, 6), 0, None); code = (S * self.pw).sum(-1)
        c = self.count[tid, code]; out = self.big[np.minimum(self.start[tid, code] + (rs.random((R, 4)) * c).astype(np.int64), len(self.big) - 1)].copy()
        miss = c == 0; self.misses += int(miss.sum()); self.draws += miss.size
        if miss.any():
            r, p = np.nonzero(miss); t = np.arange(6)[None]; tt = tid[r, p][:, None]; ss = S[r, p]
            cc = self.fcount[tt, t, ss]; v = self.fbig[np.minimum(self.fstart[tt, t, ss] + (rs.random(cc.shape) * cc).astype(np.int64), len(self.fbig) - 1)].copy()
            v[cc == 0] = np.nan; out[r, p] = v
        out = out.reshape(R, NS); bad = pres & ~np.isfinite(out)
        if bad.any():
            out[bad] = np.take_along_axis(centre, np.clip(s, 0, None)[..., None], -1)[..., 0][bad]
        out[~pres] = np.nan
        return out


class Anchor:
    """Rescales a layer's transition probabilities so that their mean over the visited frames equals a target rate."""

    def __init__(self, q, B, n0=20.0):
        self.q = q; self.B = B; self.n0 = n0; self.S = np.zeros(q.shape); self.n = np.zeros(q.shape[:3]); self.scale = np.ones(q.shape); self.frozen = False

    def __call__(self, pr, s):
        P, _, K, _ = self.q.shape; B = self.B; cur = np.clip(s, 0, None).reshape(P, B, NS); pr = pr.reshape(P, B, NS, K)
        if not self.frozen:
            for i in range(K):
                m = cur == i; self.S[:, :, i, :] += (pr * m[..., None]).sum(1); self.n[:, :, i] += m.sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                sc = self.q * (self.n[..., None] + self.n0) / (self.S + self.q * self.n0)
            self.scale = np.where(np.isfinite(sc) & (sc > 0), sc, 1.0)
        sc = self.scale[np.arange(P)[:, None, None], np.arange(NS)[None, None, :], cur]
        eye = np.arange(K)[None, None, None, :] == cur[..., None]; off = np.where(eye, 0.0, pr * sc); tot = off.sum(-1, keepdims=True)
        off *= np.minimum(1.0, 0.999 / np.maximum(tot, 1e-12))
        return (off + eye * (1 - off.sum(-1, keepdims=True))).reshape(P * B, NS, K)


def prior_layer(q, k, B):
    """Independent chains with the given rates (peptides, 24, K, K); slots with fewer than two states stay put."""
    P, _, K, _ = q.shape; T = np.nan_to_num(q).copy()
    for i in range(K):
        T[:, :, i, i] = 0; T[:, :, i, i] = 1 - T[:, :, i].sum(-1)
    T[k < 2] = np.eye(K); pep = np.repeat(np.arange(P), B)[:, None]; sl = np.arange(NS)[None]
    return lambda s, a: T[pep, sl, np.clip(s, 0, None)]


def net_layer(net, D, K, B):
    """The structure classifier of Exp 19 on generated frames (same input coding as exp19_classifier.features)."""
    P = len(D["k"]); R = P * B; q1 = np.zeros((P, 4, 20), np.float32); np.put_along_axis(q1, D["seq"][..., None], 1.0, -1)
    seq = torch.from_numpy(np.repeat(q1.reshape(P, 80), B, 0)); pres = torch.from_numpy(np.repeat(D["k"] > 0, B, 0).astype(np.float32))
    kk = torch.from_numpy(np.repeat(D["k"], B, 0).astype(np.int64)).clamp(min=1); ar = torch.arange(K); net.eval()

    def f(s, a):
        an = torch.from_numpy(np.nan_to_num(a).astype(np.float32)); st = torch.from_numpy(s)
        s1 = torch.nn.functional.one_hot(st.clamp(min=0), K).float() * (st >= 0)[..., None]
        x = torch.cat([seq, torch.sin(an) * pres, torch.cos(an) * pres, pres, s1.view(R, NS * K)], 1)
        with torch.no_grad():
            return torch.softmax(net(x).view(R, NS, K).masked_fill(ar[None, None] >= kk[:, :, None], -1e9), -1).double().numpy()
    return f


def rollout(layer, anchor, gen, tid, D, centre, steps, B, keep, rs):
    """B replicas per peptide from its first MD frame. Returns states (steps + 1, peptides, B, 24) and the angles of `keep` replicas."""
    P = len(D["k"]); R = P * B; k = np.repeat(D["k"], B, 0).astype(np.int64); pres = k > 0; tid = np.repeat(tid, B, 0); cen = np.repeat(centre, B, 0)
    s = np.repeat(D["st"][:, 0], B, 0).astype(np.int64); a = np.repeat(D["ang"][:, 0], B, 0)
    S = np.zeros((steps + 1, P, B, NS), np.int8); A = np.zeros((steps + 1, P, keep, NS), np.float32); S[0] = s.reshape(P, B, NS); A[0] = a.reshape(P, B, NS)[:, :keep]
    if hasattr(layer, "reset"):                  # a layer with memory starts every rollout with an empty history
        layer.reset()
    for t in range(1, steps + 1):
        pr = layer(s, a)
        if anchor is not None:
            pr = anchor(pr, s)
        s2 = (rs.random((R, NS, 1)) > np.cumsum(pr, -1)[..., :-1]).sum(-1)
        if hasattr(gen, "condition"):            # a generator with memory is shown the frame it continues from (Exp 23)
            gen.condition(a)
        s = np.where(pres, np.minimum(s2, np.maximum(k, 1) - 1), -1); a = gen.sample(tid, s, pres, cen, rs)
        S[t] = s.reshape(P, B, NS); A[t] = a.reshape(P, B, NS)[:, :keep]
    return S, A


def count(S, K, lag):
    """Transition counts at the given lag (in steps), summed over replicas and all start times: (peptides, 24, K, K)."""
    code = S[:-lag].astype(np.int16) * K + S[lag:]; C = np.zeros(S.shape[1:2] + (NS, K * K))
    for c in range(K * K):
        C[..., c] = (code == c).sum((0, 2))
    return C.reshape(C.shape[:2] + (K, K))


def unit_times(C, k, lag_ps):
    out = np.full(k.shape, np.nan)
    for p, s in zip(*np.nonzero(k >= 2)):
        c = C[p, s, :k[p, s], :k[p, s]]
        if (c.sum(1) > 0).all():
            out[p, s] = slow_time(rows(c), lag_ps)
    return out


PIECE = 1000                                 # frames in 50 ns, the length of the MD reference
RESOLVED = 250.0                             # ps: a unit enters the 500 ps comparison only if its time at a 50 ps lag over the whole 100 ns of MD is at least this


def piece_times(S, K, k, lag):
    """Unit relaxation times at the given lag (in steps), read from every replica and every 50 ns piece on its own and
    combined as the mean of the logs: (peptides, 24). Near the resolution of the lag a shorter trajectory reads a longer
    time, so a rollout is read in pieces as long as the MD reference instead of pooled (audit, 29 Dec 2026)."""
    P, B = S.shape[1:3]; logs = []
    for i in range(len(S) // PIECE):
        W = S[i * PIECE:(i + 1) * PIECE]; code = W[:-lag].astype(np.int16) * K + W[lag:]
        C = np.stack([(code == c).sum(0) for c in range(K * K)], -1).reshape(P, B, NS, K, K)
        logs += [np.log(unit_times(C[:, b], k, lag * LAG)) for b in range(B)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); return np.exp(np.nanmean(np.array(logs), 0))


def torsion_feats(a):
    a = a[:, np.isfinite(a[0])]
    return np.concatenate([np.sin(a), np.cos(a)], 1).astype(np.float64)


def read_out(S, A, D, K, B, pep_args=None):
    """Everything that is reported for one rollout (or for a piece of MD passed in the same shape). Events are per 100 ns."""
    k = D["k"]; C1 = count(S, K, 1); C10 = count(S, K, 10)
    out = {"events": C1 / B * (1999 / (len(S) - 1)), "events500": C10 / B * (1990 / (len(S) - 10)), "t50": piece_times(S, K, k, 1), "t500": piece_times(S, K, k, 10)}
    if pep_args is not None:
        res = []
        for p in range(len(k)):
            md = torsion_feats(D["ang"][p]); gen = np.concatenate([torsion_feats(A[1:, p, b]) for b in range(A.shape[2])])
            try:
                r = analyse(md, gen, pep_args, np.random.default_rng(0))
                res.append((r["ratio_t1"], r["null_ratio_t1"], r["insample_ratio_t1"], r["resolved"], r["t1_md_ps"]))
            except Exception:
                res.append((np.nan, np.nan, np.nan, False, np.nan))
        out["pep"] = np.array(res, float)
    return out


def summarise(name, r, md, D, K, out, B):
    """Per torsion: events observed in MD / predicted, deviance, unit relaxation times against the second half of MD."""
    k = D["k"]; tor = np.array([TORS[s % 6] for s in range(NS)]); res = {}
    off = ~np.eye(K, dtype=bool)
    for t in TORS:
        u = (k >= 2) & (tor == t)[None]
        if not u.any():
            continue
        valid = u[..., None, None] & off[None, None] & (np.arange(K)[None, None, :, None] < k[..., None, None]) & (np.arange(K)[None, None, None, :] < k[..., None, None])
        N = md["N"][valid]; m = r["events"][valid] + 0.5 / B          # the half count per replica only keeps the deviance finite; the totals do not use it
        d = {"units": int(u.sum()), "events_md": float(N.sum()), "obs_over_pred": float(N.sum() / r["events"][valid].sum()), "deviance": float(np.mean(deviance(N, m))),
             "obs_over_pred_500": float(md["N500"][valid].sum() / r["events500"][valid].sum())}
        for key in ("t50", "t500"):
            sel = u & np.isfinite(md["ref_" + key]) & md["has_ref"] & ((key == "t50") | (md["t50_full"] >= RESOLVED))
            x = np.log(r[key][sel] / md["ref_" + key][sel]); ok = np.isfinite(x)
            d[key + "_n"] = int(sel.sum()); d[key + "_found"] = int(ok.sum())
            d[key + "_ratio"] = float(np.exp(np.median(x[ok]))) if ok.sum() >= 5 else np.nan; d[key + "_error"] = float(np.median(np.abs(x[ok]))) if ok.sum() >= 5 else np.nan
        res[t] = d
    if "pep" in r:
        pp = r["pep"]; ok = (pp[:, 3] > 0) & np.isfinite(pp[:, 0]) & (pp[:, 0] > 0)
        res["peptide"] = {"n": int(ok.sum()), "ratio": float(np.exp(np.median(np.log(pp[ok, 0])))) if ok.sum() >= 5 else np.nan,
                          "error": float(np.median(np.abs(np.log(pp[ok, 0])))) if ok.sum() >= 5 else np.nan,
                          "q25": float(np.percentile(pp[ok, 0], 25)) if ok.sum() >= 5 else np.nan, "q75": float(np.percentile(pp[ok, 0], 75)) if ok.sum() >= 5 else np.nan}
    out[name] = res


def setup(a):
    """Data, context-prior rates, generators, MD reference and the function that runs and scores one rollout, for the peptides chosen by a.dev."""
    warnings.filterwarnings("ignore"); t0 = time.time()
    esplit = getattr(a, "eval_split", "4AA_test.csv")       # 4AA_val.csv: the 100 peptides of the MDGen validation split, not used by Exp 18 to 21
    train = have(split("4AA_train.csv")); test = have(split(esplit)); states = fit_states(train)
    K = max(len(s["bounds"]) for s in states.values()); val = train[::10]; fit = [n for n in train if n not in set(val)]
    ev = val if a.dev else test; src = fit if a.dev else train; tag = "dev" if a.dev else esplit.replace("4AA_", "").replace(".csv", ""); B = a.replicas; STEPS = 100000 // LAG
    print(f"{len(ev)} {'held-out training' if a.dev else tag} peptides, {B} replicas of {STEPS * LAG / 1000:.0f} ns each, {a.seeds} classifier seeds", flush=True)
    cfg18 = json.load(open(f"{HERE}/exp18_runs{SUFFIX}/test.json")); cfg = {t: tuple(v) for t, v in cfg18["config"].items()}

    De = frames(ev, states, LAG); P = len(ev); pidx = {n: i for i, n in enumerate(ev)}

    def context_prior(lag):
        """Context prior rates (peptides, 24, K, K) of the evaluated peptides for transitions at the given lag, from the other peptides only."""
        exp18_pooling.LAG = lag; R, U = records(src, states); Rt, Ut = records(ev, states); exp18_pooling.LAG = LAG
        tort = np.array([r["tor"] for r in Rt]); q2 = np.full(len(Rt), np.nan)
        for feat, alpha in sorted(set(cfg.values())):
            _, a2 = predict(fit_priors(R, alpha, feat), Rt, feat)
            for t in cfg:
                if cfg[t] == (feat, alpha):
                    q2[tort == t] = a2[tort == t]
        q = np.full((P, NS, K, K), np.nan)
        for r, v in zip(Rt, q2):
            u = Ut[r["u"]]; q[pidx[u["pep"]], (u["pos"] - 1) * 6 + TORS.index(u["tor"]), r["i"], r["j"]] = v
        return q

    def matrix(x):
        T = x.copy(); np.fill_diagonal(T, 0); np.fill_diagonal(T, 1 - T.sum(1))
        return T
    q = context_prior(LAG); q500 = context_prior(10 * LAG); slow = np.ones((P, NS))
    for p, s in zip(*np.nonzero(De["k"] >= 2)):
        kk = De["k"][p, s]; t50 = slow_time(matrix(q[p, s, :kk, :kk]), LAG); t500 = slow_time(matrix(q500[p, s, :kk, :kk]), 10 * LAG)
        if (matrix(q500[p, s, :kk, :kk]) < 0).any():                     # the 500 ps prior of this unit is not a transition matrix (rows above 1): left as it is
            continue
        if np.isfinite(t50) and np.isfinite(t500) and t500 >= 167:       # a unit faster than this is not resolved at a lag of 500 ps: left as it is
            slow[p, s] = np.clip((1 - np.exp(-LAG / t500)) / (1 - np.exp(-LAG / t50)), 0.1, 2.0)
    qlong = q * slow[..., None, None]
    print("factor on the 50 ps rates for the long-lag target, median (quartiles) over units: " +
          "; ".join(f"{t} {np.median(v):.2f} ({np.percentile(v, 25):.2f}-{np.percentile(v, 75):.2f})" for t in TORS
                    for v in [slow[(De['k'] >= 2) & (np.arange(NS) % 6 == TORS.index(t))[None]]] if len(v)), flush=True)
    centre = np.zeros((P, NS, K), np.float32)
    for p, name in enumerate(ev):
        for s in range(NS):
            c = states.get((THREE1[name[s // 6]], TORS[s % 6]))
            if c is not None:
                centre[p, s, :len(c["centre"])] = np.radians(c["centre"])

    # generators
    pos_class = np.array([0, 1, 1, 2]); Ds = frames(src, states, LAG)
    gens = {"pooled": (Generator(Ds, Ds["seq"] * 3 + pos_class[None], K), De["seq"] * 3 + pos_class[None]),
            "own": (Generator(frames(ev, states, 10), np.arange(P * 4).reshape(P, 4), K), np.arange(P * 4).reshape(P, 4))}
    del Ds

    # MD through the same read-outs: the whole trajectory for the events, the second half as reference, the first half as the noise level
    Smd = De["st"].transpose(1, 0, 2)[:, :, None, :]; h = STEPS // 2
    Cb = count(Smd[h:], K, 1); offd = ~np.eye(K, dtype=bool); full = read_out(Smd, None, De, K, 1)
    md = {"N": full["events"], "N500": full["events500"], "ref_t50": unit_times(Cb, De["k"], LAG), "ref_t500": unit_times(count(Smd[h:], K, 10), De["k"], 10 * LAG),
          "has_ref": (Cb * offd).sum((-1, -2)) >= 20, "t50_full": unit_times(count(Smd, K, 1), De["k"], LAG)}
    pep_args = types.SimpleNamespace(md_dt_ps=float(LAG), md_stride=1, gen_dt_ps=float(LAG), block_ps=12500.0, fit="first", tica_lag_ps=a.pep_lag_ps,
                                     lag_ps=a.pep_lag_ps, states=a.pep_states, bootstrap=0)
    out = {}; second = read_out(Smd[h:], None, De, K, 1)
    summarise("MD, first 50 ns", read_out(Smd[:h], None, De, K, 1), dict(md, N=second["events"], N500=second["events500"]), De, K, out, 1)
    tot = {}; summarise("whole", full, md, De, K, tot, 1)
    for t in out["MD, first 50 ns"]:             # two halves of 50 ns: a deviance here would not be comparable with that of 100 ns rollouts
        out["MD, first 50 ns"][t]["deviance"] = float("nan"); out["MD, first 50 ns"][t]["events_md"] = tot["whole"][t]["events_md"]

    def run(name, layer, anchor, gname, seed):
        gen, tid = gens[gname]; gen.misses = gen.draws = 0; rs = np.random.default_rng(1000 + seed)
        if anchor is not None:
            rollout(layer, anchor, gen, tid, De, centre, a.calib, B, 1, rs); anchor.frozen = True; gen.misses = gen.draws = 0
        S, A = rollout(layer, anchor, gen, tid, De, centre, STEPS, B, a.keep, rs)
        r = read_out(S, A, De, K, B, pep_args); summarise(name, r, md, De, K, out, B)
        out[name]["fallback"] = gen.misses / max(gen.draws, 1)
        if name == "context prior | pooled | seed 0":
            # noise floor of every read-out when the model is exactly right: replica 0 of this rollout plays the MD, the others the rollout
            D0 = dict(De, ang=A[1:, :, 0].transpose(1, 0, 2)); S0 = S[1:, :, :1]; f0 = read_out(S0, None, De, K, 1); C0 = count(S0[h:], K, 1)
            md0 = {"N": f0["events"], "N500": f0["events500"], "ref_t50": piece_times(S0[h:], K, De["k"], 1), "ref_t500": piece_times(S0[h:], K, De["k"], 10), "has_ref": (C0 * offd).sum((-1, -2)) >= 20, "t50_full": unit_times(count(S0, K, 1), De["k"], LAG)}
            summarise("same model", read_out(S[:, :, 1:], A[:, :, 1:], D0, K, B - 1, pep_args), md0, D0, K, out, B - 1)
            # that row is one draw. Its sampling distribution: every kept replica plays the MD in turn, the other kept ones the rollout
            dr = {"peptide_ratio": [], "peptide_error": [], "peptide_n": []}; tmp = {}
            for r0 in range(a.keep):
                o = [b for b in range(a.keep) if b != r0]; Dr = dict(De, ang=A[1:, :, r0].transpose(1, 0, 2)); Sr = S[1:, :, r0:r0 + 1]; fr = read_out(Sr, None, De, K, 1); Cr = count(Sr[h:], K, 1)
                mdr = {"N": fr["events"], "N500": fr["events500"], "ref_t50": piece_times(Sr[h:], K, De["k"], 1), "ref_t500": piece_times(Sr[h:], K, De["k"], 10), "has_ref": (Cr * offd).sum((-1, -2)) >= 20, "t50_full": unit_times(count(Sr, K, 1), De["k"], LAG)}
                summarise("d", read_out(S[:, :, o], A[:, :, o], Dr, K, len(o), pep_args), mdr, Dr, K, tmp, len(o))
                for x in ("ratio", "error", "n"):
                    dr["peptide_" + x].append(tmp["d"]["peptide"][x])
                for t in TORS:
                    if t in tmp["d"]:
                        for x in ("obs_over_pred", "t50_ratio", "t500_ratio"):
                            dr.setdefault(t, {}).setdefault(x, []).append(tmp["d"][t][x])
            out["same model, draws"] = dr; v = np.array(dr["peptide_ratio"]); f = lambda u: f"{np.nanmean(u):.2f} (sd {np.nanstd(u, ddof=1):.2f}, {np.nanmin(u):.2f} to {np.nanmax(u):.2f})"
            print(f"  a correct model, {a.keep} draws (each kept replica as the MD in turn): peptide ratio {f(v)}, error {f(np.array(dr['peptide_error']))}; "
                  + "; ".join(f"{t} time at 500 ps {f(np.array(dr[t]['t500_ratio']))}" for t in ("psi", "chi1", "chi2") if t in dr and np.isfinite(dr[t]["t500_ratio"]).any()), flush=True)
        if "null" not in out:
            pp = r["pep"]; ok = (pp[:, 3] > 0) & np.isfinite(pp[:, 1]) & (pp[:, 1] > 0)
            out["null"] = {"n": int(ok.sum()), "ratio": float(np.exp(np.median(np.log(pp[ok, 1])))), "error": float(np.median(np.abs(np.log(pp[ok, 1])))),
                           "insample": float(np.nanmedian(pp[pp[:, 3] > 0, 2])), "t1_md_ps_median": float(np.nanmedian(pp[pp[:, 3] > 0, 4]))}
        print(f"  {name}: done at {time.time() - t0:.0f} s; unseen state combinations in {100 * out[name]['fallback']:.2f}% of residue draws", flush=True)
    return types.SimpleNamespace(**locals())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", action="store_true"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--replicas", type=int, default=16); ap.add_argument("--keep", type=int, default=8); ap.add_argument("--calib", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--pep_states", type=int, default=20); ap.add_argument("--pep_lag_ps", type=float, default=200.0)
    ap.add_argument("--eval_split", default="4AA_test.csv"); a = ap.parse_args()
    c = setup(a); gens, q, qlong, De, K, B, run, fit, val, states, out, tag, t0 = (getattr(c, n) for n in "gens q qlong De K B run fit val states out tag t0".split())
    for g in gens:
        run(f"context prior | {g} | seed 0", prior_layer(q, De["k"], B), None, g, 0)
        run(f"context prior, long lag | {g} | seed 0", prior_layer(qlong, De["k"], B), None, g, 0)
    os.makedirs(f"{DATA}/exp20_nets{SUFFIX}", exist_ok=True); Df = Dv = None
    for seed in range(a.seeds):
        path = f"{DATA}/exp20_nets{SUFFIX}/structure_seed{seed}.pt"; net = mlp(80 + 3 * NS + NS * K, NS * K, 256, 0.3)
        if os.path.exists(path):
            net.load_state_dict(torch.load(path))
        else:
            if Df is None:
                Df, Dv = frames(fit, states, LAG), frames(val, states, LAG)
            net, best, final, curve = train_structure(Df, Dv, K, seed, a.steps, 500, False, 256, 0.3, 0.01); net.load_state_dict(best[1]); torch.save(best[1], path)
            print(f"  trained structure classifier seed {seed}: held-out cross-entropy {best[0]:.5f} at step {best[2]}", flush=True)
        for g in gens:
            run(f"structure classifier | {g} | seed {seed}", net_layer(net, De, K, B), None, g, seed)
            run(f"anchored classifier | {g} | seed {seed}", net_layer(net, De, K, B), Anchor(q, B), g, seed)
            run(f"anchored classifier, long lag | {g} | seed {seed}", net_layer(net, De, K, B), Anchor(qlong, B), g, seed)
    os.makedirs(f"{HERE}/exp20_runs{SUFFIX}", exist_ok=True); json.dump(out, open(f"{HERE}/exp20_runs{SUFFIX}/{tag}.json", "w"), indent=1)

    def cell(vals):
        v = np.array(vals, float)
        return (f"{np.nanmean(v):.3g}" if len(v) == 1 else f"{np.nanmean(v):.3g} ({np.nanmin(v):.3g}-{np.nanmax(v):.3g})").rjust(22)
    names = ["MD, first 50 ns", "same model"] + [f"{l} | {g}" for g in gens for l in ("context prior", "context prior, long lag", "structure classifier", "anchored classifier", "anchored classifier, long lag")]
    get = lambda nm, t, c: [out[nm][t][c]] if nm in out else [out[f"{nm} | seed {s}"][t][c] for s in range(a.seeds if not nm.startswith("context") else 1) if t in out[f"{nm} | seed {s}"]]
    cols = [("obs_over_pred", "events MD/rollout"), ("obs_over_pred_500", "same, 500 ps lag"), ("deviance", "deviance"), ("t50_ratio", "time ratio, 50 ps"), ("t50_error", "time error, 50 ps"), ("t500_ratio", "time ratio, 500 ps"), ("t500_error", "time error, 500 ps")]
    for t in TORS:
        if t not in out["MD, first 50 ns"]:
            continue
        d = out["MD, first 50 ns"][t]
        print(f"\n{t}  ({d['units']} units, {d['events_md']:.0f} transitions in MD, {d['t50_n']} units with a reference time)")
        print(f"  {'layer | generator':40s}" + "".join(f"{c[1]:>22s}" for c in cols) + "     mean (lowest-highest seed)")
        for nm in names:
            print(f"  {nm:40s}" + "".join(cell(get(nm, t, c[0])) for c in cols))
    print(f"\npeptide slowest timescale, rollout / MD (second 50 ns), peptides with a resolved timescale; two quarters of MD against each other: "
          f"median ratio {out['null']['ratio']:.2f}, median error {out['null']['error']:.2f}, n {out['null']['n']}; median MD timescale {out['null']['t1_md_ps_median']:.0f} ps")
    print(f"  {'layer | generator':40s}" + "".join(f"{c:>22s}" for c in ("peptides", "median ratio", "median error", "lower quartile", "upper quartile")))
    for nm in names[1:]:
        print(f"  {nm:40s}" + "".join(cell(get(nm, "peptide", c)) for c in ("n", "ratio", "error", "q25", "q75")))
    print(f"\nwrote exp20_runs{SUFFIX}/{tag}.json in {time.time() - t0:.0f} s")
