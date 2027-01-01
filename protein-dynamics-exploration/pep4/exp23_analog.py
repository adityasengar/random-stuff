"""Exp 23: does a generator that sees the previous frame close the gap at the peptide level?

In Exp 20 and 22 the generator was memoryless: the next frame depended on the states only. Here the
next frame of a residue is taken from stored (frame, next frame) pairs of training-peptide residues
of the same type and chain position: one of the k pairs whose first frame is nearest to the current
frame of the rollout ("analog" generator, after analog forecasting in meteorology). Two uses:

  with a layer   the layer picks the next states as before; the pair is taken among pairs that end
                 in those states
  free           no layer and no states: the pair is taken among all pairs of that residue type and
                 position, and the states are read off the frame it ends in

Read-outs are those of Exp 20 (same code, same "same model" row).

  python exp23_analog.py --dev      # rehearsal on 40 held-out training peptides
  python exp23_analog.py --eval_split 4AA_val.csv
"""
import os, sys, json, time, argparse
import numpy as np, torch
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pep_common import HERE, DATA, SUFFIX
from exp19_classifier import mlp
from exp20_rollout import setup, frames, Generator, Anchor, net_layer, prior_layer, read_out, summarise, TORS, NS, LAG


def emb(a):
    """Six torsions as sines and cosines; absent torsions as zeros."""
    return np.nan_to_num(np.concatenate([np.sin(a), np.cos(a)], -1)).astype(np.float32)


class Analog:
    """Next frame of a residue from stored (frame, next frame) pairs with the same table id: one of the k pairs nearest to the current frame."""

    def __init__(self, D, tid, K, k, by_state, base=None):
        n, F, _ = D["ang"].shape; A = D["ang"].reshape(n, F, 4, 6); S = D["st"].reshape(n, F, 4, 6).astype(np.int64)
        self.pw = K ** np.arange(6); self.NC = K ** 6; self.k = k; self.by_state = by_state; self.base = base
        key = np.broadcast_to(tid[:, None, :], (n, F - 1, 4)).astype(np.int64)
        if by_state:
            key = key * self.NC + (np.clip(S[:, 1:], 0, None) * self.pw).sum(-1)
        key = key.ravel(); order = np.argsort(key, kind="stable")
        self.X = emb(A[:, :-1].reshape(-1, 6))[order]; self.Y = A[:, 1:].reshape(-1, 6)[order]; self.SY = S[:, 1:].reshape(-1, 6)[order].astype(np.int8)
        keys, start, count = np.unique(key[order], return_index=True, return_counts=True)
        self.where = dict(zip(keys.tolist(), zip(start.tolist(), count.tolist()))); self.trees = {}; self.misses = self.draws = 0; self.prev = None

    def condition(self, a):
        self.prev = a

    def pick(self, key, q, rs):
        """For every row the index of a stored pair with that key, among the k nearest to q; -1 if the key has no pairs."""
        idx = np.full(len(key), -1, np.int64); order = np.argsort(key, kind="stable"); cuts = np.flatnonzero(np.diff(key[order])) + 1
        for seg in np.split(order, cuts):
            w = self.where.get(int(key[seg[0]]))
            if w is None:
                continue
            st, m = w
            if m <= self.k:
                idx[seg] = st + rs.integers(0, m, len(seg)); continue
            if m <= 256:
                d = ((q[seg][:, None, :] - self.X[st:st + m][None]) ** 2).sum(-1); nn = np.argpartition(d, self.k - 1, 1)[:, :self.k]
            else:
                tree = self.trees.get(st)
                if tree is None:
                    tree = self.trees[st] = cKDTree(self.X[st:st + m])
                nn = tree.query(q[seg], self.k, workers=-1 if len(seg) > 256 else 1)[1]
            idx[seg] = st + nn[np.arange(len(seg)), rs.integers(0, self.k, len(seg))]
        return idx

    def sample(self, tid, s, pres, centre, rs):
        """As Generator.sample, but conditioned on the frame given to condition()."""
        R = len(s); S = np.clip(s.reshape(R, 4, 6), 0, None); key = (tid * self.NC + (S * self.pw).sum(-1)).ravel()
        idx = self.pick(key, emb(self.prev.reshape(R * 4, 6)), rs); miss = idx < 0; self.misses += int(miss.sum()); self.draws += miss.size
        out = self.Y[np.maximum(idx, 0)].copy()
        if miss.any():                           # no stored pair ends in this combination of states: the memoryless generator
            out[miss] = self.base.sample(tid, s, pres, centre, rs).reshape(R * 4, 6)[miss]
        out = out.reshape(R, NS); bad = pres & ~np.isfinite(out)
        if bad.any():
            out[bad] = np.take_along_axis(centre, np.clip(s, 0, None)[..., None], -1)[..., 0][bad]
        out[~pres] = np.nan
        return out

    def free(self, tid, a, rs):
        """No layer: next angles and the states they are in, from pairs of the same table id."""
        R = len(a); idx = self.pick(tid.ravel().astype(np.int64), emb(a.reshape(R * 4, 6)), rs)
        return self.Y[idx].reshape(R, NS).copy(), self.SY[idx].reshape(R, NS).astype(np.int64)


def rollout_free(gen, tid, D, steps, B, keep, rs):
    P = len(D["k"]); R = P * B; tid = np.repeat(tid, B, 0); pres = np.repeat(D["k"], B, 0) > 0
    s = np.repeat(D["st"][:, 0], B, 0).astype(np.int64); a = np.repeat(D["ang"][:, 0], B, 0)
    S = np.zeros((steps + 1, P, B, NS), np.int8); A = np.zeros((steps + 1, P, keep, NS), np.float32); S[0] = s.reshape(P, B, NS); A[0] = a.reshape(P, B, NS)[:, :keep]
    for t in range(1, steps + 1):
        a, s = gen.free(tid, a, rs); a[~pres] = np.nan; s = np.where(pres, np.clip(s, 0, None), -1)
        S[t] = s.reshape(P, B, NS); A[t] = a.reshape(P, B, NS)[:, :keep]
    return S, A


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", action="store_true"); ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--replicas", type=int, default=16); ap.add_argument("--keep", type=int, default=8); ap.add_argument("--calib", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--pep_states", type=int, default=20); ap.add_argument("--pep_lag_ps", type=float, default=200.0)
    ap.add_argument("--eval_split", default="4AA_test.csv"); ap.add_argument("--k", type=int, nargs="+", default=[10])
    ap.add_argument("--history", action="store_true", help="also the history layer of Exp 22, anchored, with the analog generator")
    ap.add_argument("--save", default=None, help="only the free generator: write its replicas as torsion files to SAVE/rep0, SAVE/rep1, ... (for exp20_external.py)")
    ap.add_argument("--save_reps", type=int, default=2); a = ap.parse_args()
    c = setup(a); gens, q, De, K, B, run, out, tag, t0 = (getattr(c, n) for n in "gens q De K B run out tag t0".split())
    Ds = frames(c.src, c.states, LAG); tid_s = Ds["seq"] * 3 + c.pos_class[None]; tid_e = De["seq"] * 3 + c.pos_class[None]
    if a.save:
        from pep_common import load, SYMMETRIC
        fr = Analog(Ds, tid_s, K, a.k[0], False); S, A = rollout_free(fr, tid_e, De, c.STEPS, a.save_reps, a.save_reps, np.random.default_rng(2000))
        for r in range(a.save_reps):
            os.makedirs(f"{a.save}/rep{r}", exist_ok=True)
            for p, name in enumerate(De["names"]):
                labs = load(name)[1]; cols = [(int(pp) - 1) * 6 + TORS.index(t) for pp, _, t in labs]; X = A[1:, p, r][:, cols].copy()
                for j, (_, rr, t) in enumerate(labs):      # angles in memory are doubled for symmetric side chains, and `load` doubles what it reads: store the half
                    if (rr, t) in SYMMETRIC:
                        X[:, j] /= 2
                np.savez(f"{a.save}/rep{r}/{name}.npz", ang=X, labels=np.array([f"{pp}:{rr}:{t}" for pp, rr, t in labs]), dt_ps=float(LAG), n_frames=c.STEPS)
        print(f"wrote {a.save_reps} replicas of the free analog generator for {len(De['names'])} peptides to {a.save}"); raise SystemExit
    run("context prior | pooled | seed 0", prior_layer(q, De["k"], B), None, "pooled", 0)      # the memoryless generator of Exp 20, and the "same model" row
    names = ["same model", "context prior | pooled | seed 0"]
    for k in a.k:
        g = f"analog k={k}"; gens[g] = (Analog(Ds, tid_s, K, k, True, gens["pooled"][0]), tid_e)
        run(f"context prior | {g} | seed 0", prior_layer(q, De["k"], B), None, g, 0); names.append(f"context prior | {g} | seed 0")
        for seed in range(a.seeds):
            net = mlp(80 + 3 * NS + NS * K, NS * K, 256, 0.3); net.load_state_dict(torch.load(f"{DATA}/exp20_nets{SUFFIX}/structure_seed{seed}.pt"))
            run(f"structure classifier | {g} | seed {seed}", net_layer(net, De, K, B), None, g, seed)
            run(f"anchored classifier | {g} | seed {seed}", net_layer(net, De, K, B), Anchor(q, B), g, seed)
            names += [f"structure classifier | {g} | seed {seed}", f"anchored classifier | {g} | seed {seed}"]
            if a.history:
                from exp22_history import HistoryLayer, HIST
                hn = mlp(80 + 3 * NS + NS * K * (1 + len(HIST)) + NS, NS * K, 256, 0.3); hn.load_state_dict(torch.load(f"{DATA}/exp22_nets{SUFFIX}/history_seed{seed}.pt"))
                run(f"anchored history classifier | {g} | seed {seed}", HistoryLayer(hn, De, K, B), Anchor(q, B), g, seed); names.append(f"anchored history classifier | {g} | seed {seed}")
        gens[g][0].trees.clear()
        fr = Analog(Ds, tid_s, K, k, False); nm = f"no layer | free analog k={k}"
        S, A = rollout_free(fr, tid_e, De, c.STEPS, B, a.keep, np.random.default_rng(1000))
        summarise(nm, read_out(S, A, De, K, B, c.pep_args), c.md, De, K, out, B); out[nm]["fallback"] = 0.0; names.append(nm); del fr
        print(f"  {nm}: done at {time.time() - t0:.0f} s", flush=True)
    tag += "_history" if a.history else ""
    os.makedirs(f"{HERE}/exp23_runs{SUFFIX}", exist_ok=True); json.dump(out, open(f"{HERE}/exp23_runs{SUFFIX}/{tag}.json", "w"), indent=1)
    cols = [("obs_over_pred", "events MD/rollout"), ("obs_over_pred_500", "same, 500 ps lag"), ("deviance", "deviance"), ("t50_ratio", "time ratio, 50 ps"), ("t50_error", "time error, 50 ps"), ("t500_ratio", "time ratio, 500 ps"), ("t500_error", "time error, 500 ps")]
    for t in TORS:
        if t not in out["MD, first 50 ns"]:
            continue
        d = out["MD, first 50 ns"][t]
        print(f"\n{t}  ({d['units']} units, {d['events_md']:.0f} transitions in MD; 500 ps columns on {out[names[1]][t]['t500_n']} units)")
        print(f"  {'layer | generator':48s}" + "".join(f"{x[1]:>20s}" for x in cols))
        for nm in ["MD, first 50 ns"] + names:
            print(f"  {nm:48s}" + "".join(f"{out[nm][t][x[0]]:20.3g}" for x in cols))
    print(f"\npeptide slowest timescale, rollout / MD (second 50 ns), peptides with a resolved timescale")
    print(f"  {'layer | generator':48s}" + "".join(f"{x:>20s}" for x in ("peptides", "median ratio", "median error", "lower quartile", "upper quartile")))
    for nm in names:
        print(f"  {nm:48s}" + "".join(f"{out[nm]['peptide'][x]:20.3g}" for x in ("n", "ratio", "error", "q25", "q75")))
    print(f"\nwrote exp23_runs{SUFFIX}/{tag}.json in {time.time() - t0:.0f} s")
