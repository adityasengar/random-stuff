"""Exp 22: a kinetic layer with memory, on unseen peptides.

Exp 20 and 21: a unit's transitions at a 50 ps step depend on more than the current frame, and a
rollout whose generator redraws each frame from the states alone forgets everything else. Here the
layer carries its own memory. The structure classifier of Exp 19 gets, in addition to the current
frame, the states of all units 1, 2, 4, 8 and 16 steps earlier and, for each unit, how long it has
been in its present state. In a rollout these are the layer's own past outputs, so nothing is asked
of the generator. This is the conditioning on several past frames that video and weather models use.

Compared, each with and without anchoring to the context prior's rates (Exp 20), pooled generator:
  structure classifier   current frame only (the networks of Exp 20);
  history classifier     current frame and the history of states. Same size and training settings;
                         nothing was tuned for it.

Scores: cross-entropy and expected transitions along MD frames (as Exp 19), then the rollout
read-outs of Exp 20.

  python exp22_history.py --dev     # held-out training peptides
  python exp22_history.py           # the test peptides of Exp 18 to 20
  python exp22_history.py --eval_split 4AA_val.csv     # 100 peptides no earlier experiment has used
"""
import argparse
import json
import os
import time
import numpy as np
import torch
from pep_common import HERE, DATA, SUFFIX
from exp18_pooling import LAG
from exp19_classifier import features, mlp, train_structure
from exp20_rollout import setup, frames, Anchor, net_layer, prior_layer, TORS, NS

HIST = (1, 2, 4, 8, 16); DMAX = 400          # steps back; longest dwell time that is told apart (20 ns)
torch.set_num_threads(8)


def history(st, K):
    """Per frame: one-hot states HIST steps earlier (the first frame stands in before the start) and scaled log dwell time."""
    n, F, _ = st.shape; parts = []; t = np.arange(F)
    for h in HIST:
        prev = st[:, np.maximum(t - h, 0)]; o = np.zeros((n, F, NS, K), np.float32)
        np.put_along_axis(o, np.clip(prev, 0, K - 1).astype(np.int64)[..., None], 1.0, -1); parts.append((o * (prev >= 0)[..., None]).reshape(n, F, NS * K))
    change = np.ones((n, F, NS), bool); change[:, 1:] = st[:, 1:] != st[:, :-1]
    dwell = t[None, :, None] - np.maximum.accumulate(np.where(change, t[None, :, None], 0), axis=1)
    parts.append((np.log1p(np.minimum(dwell, DMAX)) / np.log1p(DMAX)).astype(np.float32))
    return np.concatenate(parts, -1)


def features_hist(D, K):
    return torch.cat([features(D, K), torch.from_numpy(history(D["st"], K))], -1)


class HistoryLayer:
    """The history classifier in a rollout: keeps the last states it produced and the dwell times."""

    def __init__(self, net, D, K, B):
        self.net = net; self.K = K; self.B = B; net.eval()
        P = len(D["k"]); R = P * B; q1 = np.zeros((P, 4, 20), np.float32); np.put_along_axis(q1, D["seq"][..., None], 1.0, -1)
        self.seq = torch.from_numpy(np.repeat(q1.reshape(P, 80), B, 0)); self.pres = torch.from_numpy(np.repeat(D["k"] > 0, B, 0).astype(np.float32))
        self.kk = torch.from_numpy(np.repeat(D["k"], B, 0).astype(np.int64)).clamp(min=1); self.ar = torch.arange(K); self.reset()

    def reset(self):
        self.buf = None

    def __call__(self, s, a):
        K = self.K; R = len(s)
        if self.buf is None:
            self.buf = np.repeat(s[None], max(HIST), 0); self.dwell = np.zeros(s.shape)
        else:
            self.dwell = np.where(s != self.buf[-1], 0, self.dwell + 1)
        an = torch.from_numpy(np.nan_to_num(a).astype(np.float32)); oh = lambda x: torch.nn.functional.one_hot(torch.from_numpy(x).clamp(min=0), K).float() * (torch.from_numpy(x) >= 0)[..., None]
        x = torch.cat([self.seq, torch.sin(an) * self.pres, torch.cos(an) * self.pres, self.pres, oh(s).view(R, NS * K)] + [oh(self.buf[-h]).view(R, NS * K) for h in HIST] +
                      [torch.from_numpy((np.log1p(np.minimum(self.dwell, DMAX)) / np.log1p(DMAX)).astype(np.float32))], 1)
        with torch.no_grad():
            pr = torch.softmax(self.net(x).view(R, NS, K).masked_fill(self.ar[None, None] >= self.kk[:, :, None], -1e9), -1).double().numpy()
        self.buf = np.concatenate([self.buf[1:], s[None]])
        return pr


def teacher_forced(net, X, D, K):
    """Along MD frames: cross-entropy per step of every unit and expected transitions (peptides, 24, K, K)."""
    net.eval(); P, F = X.shape[:2]; kk = torch.from_numpy(D["k"].astype(np.int64)).clamp(min=1); ar = torch.arange(K); ce = np.zeros((P, NS)); m = np.zeros((P, NS, K, K))
    for p in range(P):
        with torch.no_grad():
            pr = torch.softmax(net(X[p, :-1]).view(F - 1, NS, K).masked_fill(ar[None, None] >= kk[p][None, :, None], -1e9), -1).double().numpy()
        cur = np.clip(D["st"][p, :-1], 0, None).astype(int); nxt = np.clip(D["st"][p, 1:], 0, None).astype(int)
        ce[p] = -np.log(np.maximum(np.take_along_axis(pr, nxt[..., None], -1)[..., 0], 1e-12)).mean(0)
        for i in range(K):
            m[p, :, i, :] = (pr * (cur == i)[..., None]).sum(0)
    return ce, m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", action="store_true"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--replicas", type=int, default=16); ap.add_argument("--keep", type=int, default=8); ap.add_argument("--calib", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--pep_states", type=int, default=20); ap.add_argument("--pep_lag_ps", type=float, default=200.0)
    ap.add_argument("--eval_split", default="4AA_test.csv"); a = ap.parse_args()
    c = setup(a); De, K, B, q, out, run, t0 = c.De, c.K, c.B, c.q, c.out, c.run, c.t0; k = De["k"]; tor = np.array([TORS[s % 6] for s in range(NS)]); offd = ~np.eye(K, dtype=bool)
    Xe = {"structure": features(De, K), "history": features_hist(De, K)}; Df = Dv = None; tf = {}
    os.makedirs(f"{DATA}/exp22_nets{SUFFIX}", exist_ok=True)
    run("context prior | pooled | seed 0", prior_layer(q, k, B), None, "pooled", 0)       # also gives the "same model" noise floor
    for seed in range(a.seeds):
        nets = {}
        for kind, d_in, feat, path in (("structure", 80 + 3 * NS + NS * K, features, f"{DATA}/exp20_nets{SUFFIX}/structure_seed{seed}.pt"),
                                       ("history", 80 + 3 * NS + NS * K * (1 + len(HIST)) + NS, features_hist, f"{DATA}/exp22_nets{SUFFIX}/history_seed{seed}.pt")):
            net = mlp(d_in, NS * K, 256, 0.3)
            if os.path.exists(path):
                net.load_state_dict(torch.load(path))
            else:
                if Df is None:
                    Df, Dv = frames(c.fit, c.states, LAG), frames(c.val, c.states, LAG)
                net, best, final, curve = train_structure(Df, Dv, K, seed, a.steps, 500, False, 256, 0.3, 0.01, feat); net.load_state_dict(best[1]); torch.save(best[1], path)
                print(f"  trained {kind} classifier seed {seed}: held-out cross-entropy {best[0]:.5f} at step {best[2]}; curve " + " ".join(f"{v:.4f}" for _, v in curve[::2]), flush=True)
            nets[kind] = net; ce, m = teacher_forced(net, Xe[kind], De, K)
            for t in TORS:
                u = (k >= 2) & (tor == t)[None]
                if u.any():
                    tf[f"{kind} | {t} | {seed}"] = (float(ce[u].mean()), float((c.md["N"] * offd)[u].sum() / (m * offd)[u].sum()))
        run(f"structure classifier | pooled | seed {seed}", net_layer(nets["structure"], De, K, B), None, "pooled", seed)
        run(f"history classifier | pooled | seed {seed}", HistoryLayer(nets["history"], De, K, B), None, "pooled", seed)
        run(f"anchored classifier | pooled | seed {seed}", net_layer(nets["structure"], De, K, B), Anchor(q, B), "pooled", seed)
        run(f"anchored history classifier | pooled | seed {seed}", HistoryLayer(nets["history"], De, K, B), Anchor(q, B), "pooled", seed)
    out["teacher_forced"] = tf; os.makedirs(f"{HERE}/exp22_runs{SUFFIX}", exist_ok=True); json.dump(out, open(f"{HERE}/exp22_runs{SUFFIX}/{c.tag}.json", "w"), indent=1)

    def cell(v):
        v = np.array(v, float)
        return f"{np.nanmean(v):.3g} ({np.nanmin(v):.3g}-{np.nanmax(v):.3g})".rjust(24)
    layers = ("structure classifier", "history classifier", "anchored classifier", "anchored history classifier"); S = range(a.seeds)
    cols = [("obs_over_pred", "events MD/rollout"), ("t50_ratio", "time ratio, 50 ps"), ("t50_error", "time error, 50 ps"), ("t500_ratio", "time ratio, 500 ps"), ("t500_error", "time error, 500 ps")]
    for t in TORS:
        if t not in out["MD, first 50 ns"]:
            continue
        d = out["MD, first 50 ns"][t]
        print(f"\n{t}  ({d['units']} units, {d['events_md']:.0f} transitions in MD, {d['t50_n']} units with a reference time)     mean (lowest-highest seed)")
        print(f"  {'layer':30s}{'cross-entropy, MD frames':>24s}{'events MD/expected':>24s}" + "".join(f"{x[1]:>24s}" for x in cols))
        print(f"  {'MD, first 50 ns':30s}{'':24s}{'':24s}" + "".join(f"{d[x[0]]:24.3g}" for x in cols))
        for nm, key in (("same model", "same model"), ("context prior", "context prior | pooled | seed 0")):
            print(f"  {nm:30s}{'':24s}{'':24s}" + "".join(f"{out[key][t][x[0]]:24.3g}" for x in cols))
        for l in layers:
            kind = "history" if "history" in l else "structure"; anch = l.startswith("anchored")
            print(f"  {l:30s}" + ("".rjust(48) if anch else cell([tf[f"{kind} | {t} | {s}"][0] for s in S]) + cell([tf[f"{kind} | {t} | {s}"][1] for s in S])) +
                  "".join(cell([out[f"{l} | pooled | seed {s}"][t][x[0]] for s in S]) for x in cols))
    print(f"\npeptide slowest timescale, rollout / MD (second 50 ns); two quarters of MD against each other: median ratio {out['null']['ratio']:.2f}, median error {out['null']['error']:.2f}, n {out['null']['n']}")
    print(f"  {'layer':30s}" + "".join(f"{x:>24s}" for x in ("peptides", "median ratio", "median error", "lower quartile", "upper quartile")))
    for nm, key in (("same model", "same model"), ("context prior", "context prior | pooled | seed 0")):
        print(f"  {nm:30s}" + "".join(f"{out[key]['peptide'][x]:24.3g}" for x in ("n", "ratio", "error", "q25", "q75")))
    for l in layers:
        print(f"  {l:30s}" + "".join(cell([out[f"{l} | pooled | seed {s}"]["peptide"][x] for s in S]) for x in ("n", "ratio", "error", "q25", "q75")))
    print(f"\nwrote exp22_runs{SUFFIX}/{c.tag}.json in {time.time() - t0:.0f} s")
