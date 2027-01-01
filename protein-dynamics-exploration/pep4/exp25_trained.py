"""Exp 25: a trained generator with the information the analog generator has.

The analog generator of Exp 23 copies a residue's next torsions from stored training pairs. Here a
network is trained on the same pairs to model the same conditional distribution,

    p(next six torsions of a residue | its current six torsions, residue type, chain position),

and is rolled out the same way (every residue independently, no layer, no states). The network is
autoregressive over the six torsions; every torsion is a categorical distribution over 72 bins of
5 degrees, and the angle is drawn uniformly inside the chosen bin. Training is maximum likelihood
on the training peptides; nothing of the evaluated peptides is used. Read-outs are those of Exp 20.

  python exp25_trained.py --dev                       # rehearsal on 40 held-out training peptides
  python exp25_trained.py --eval_split 4AA_val.csv
"""
import os, sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pep_common import HERE, DATA, SUFFIX, NBINS
from exp19_classifier import mlp
from exp20_rollout import setup, frames, prior_layer, read_out, summarise, TORS, NS, LAG
from exp23_analog import Analog, rollout_free

NB = 72
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def context(prev, tid):
    """prev (N, 6) angles, nan if absent; tid (N,) residue type * 3 + position class. Returns (N, 41)."""
    pres = torch.isfinite(prev); p = torch.nan_to_num(prev); f = pres.float()
    return torch.cat([torch.nn.functional.one_hot(tid // 3, 20).float(), torch.nn.functional.one_hot(tid % 3, 3).float(), torch.sin(p) * f, torch.cos(p) * f, f], 1)


def side(X, T, idx, ok):
    """Features of a neighbouring residue (rows idx of X, T), zeroed where there is none: sin, cos, presence, type, flag. (N, 39)"""
    x = X[idx]; pres = torch.isfinite(x); p = torch.nan_to_num(x); f = pres.float(); o = ok.float()[:, None]
    return torch.cat([torch.sin(p) * f, torch.cos(p) * f, f, torch.nn.functional.one_hot(T[idx] // 3, 20).float(), torch.ones_like(o)], 1) * o


def neighbours(X, T, rows, mode, Y=None):
    """Extra context for residues `rows` of a frame-ordered table (four consecutive rows are one peptide frame).
    "past": the current torsions of the residues before and after. "chain": also the next torsions of the residue before."""
    if mode == "none":
        return X.new_zeros((len(rows), 0))
    pos = rows % 4; l = torch.clamp(rows - 1, min=0); r = torch.clamp(rows + 1, max=len(X) - 1); f = [side(X, T, l, pos > 0), side(X, T, r, pos < 3)]
    if mode == "chain":
        y = Y[l]; m = torch.isfinite(y).float() * (pos > 0).float()[:, None]; y = torch.nan_to_num(y); f.append(torch.cat([torch.sin(y) * m, torch.cos(y) * m, m], 1))
    return torch.cat(f, 1)


EXTRA = {"none": 0, "past": 78, "chain": 96}


def net_input(ctx, nxt, j):
    """Input for torsion j: the context, the next torsions before j, and which torsion is asked for."""
    m = (torch.arange(6, device=ctx.device)[None] < j[:, None]).float() * torch.isfinite(nxt).float(); n = torch.nan_to_num(nxt)
    return torch.cat([ctx, torch.sin(n) * m, torch.cos(n) * m, torch.nn.functional.one_hot(j, 6).float()], 1)


def to_bin(x):
    return torch.clamp(((torch.nan_to_num(x) + np.pi) / (2 * np.pi) * NB).long(), 0, NB - 1)


def pairs(D, tid):
    n, F, _ = D["ang"].shape; A = torch.from_numpy(D["ang"].reshape(n, F, 4, 6))
    return A[:, :-1].reshape(-1, 6), A[:, 1:].reshape(-1, 6), torch.from_numpy(np.broadcast_to(tid[:, None, :], (n, F - 1, 4)).reshape(-1).astype(np.int64))


def nll(net, X, Y, T, rows, mode="none"):
    """Mean negative log-likelihood per present torsion (nats, density over bins), and per torsion."""
    x, y, t = X[rows].to(DEV), Y[rows].to(DEV), T[rows].to(DEV); ctx = torch.cat([context(x, t), neighbours(X, T, rows, mode, Y).to(DEV)], 1).repeat_interleave(6, 0); yy = y.repeat_interleave(6, 0)
    j = torch.arange(6, device=DEV).repeat(len(rows)); w = torch.isfinite(y).reshape(-1).float()
    ce = torch.nn.functional.cross_entropy(net(net_input(ctx, yy, j)), to_bin(y).reshape(-1), reduction="none")
    return (ce * w).sum() / w.sum(), [float((ce * w)[j == k].sum() / max(float(w[j == k].sum()), 1)) for k in range(6)]


def train(Xf, Yf, Tf, Xv, Yv, Tv, seed, steps, batch, width, log=True, mode="none"):
    torch.manual_seed(seed); net = mlp(41 + EXTRA[mode] + 18, NB, width).to(DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); g = torch.Generator().manual_seed(seed); vrows = torch.randperm(len(Xv), generator=g)[:200000]; curve = []
    for s in range(1, steps + 1):
        loss, _ = nll(net, Xf, Yf, Tf, torch.randint(0, len(Xf), (batch,), generator=g), mode); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if s % 1000 == 0 or s == steps:
            net.eval()
            with torch.no_grad():
                v = [nll(net, Xv, Yv, Tv, vrows[i:i + 50000], mode) for i in range(0, len(vrows), 50000)]
            net.train(); curve.append((s, float(np.mean([float(a) for a, _ in v])), np.mean([b for _, b in v], 0).tolist()))
            if log:
                print(f"    step {s}: held-out negative log-likelihood per torsion {curve[-1][1]:.4f}   by torsion " + " ".join(f"{x:.3f}" for x in curve[-1][2]), flush=True)
    return net.eval(), curve


@torch.no_grad()
def sample(net, prev, tid, g, mode="none"):
    """Next angles (N, 6) given the current ones; absent torsions stay nan. Rows are frame-ordered (four per peptide replica)."""
    rows = torch.arange(len(prev), device=prev.device)
    if mode != "chain":
        return draw(net, torch.cat([context(prev, tid), neighbours(prev, tid, rows, mode)], 1), prev, g)
    nxt = torch.full_like(prev, float("nan"))
    for p in range(4):                                     # along the chain: a residue sees the new torsions of the one before it
        r = rows[p::4]; nxt[r] = draw(net, torch.cat([context(prev[r], tid[r]), neighbours(prev, tid, r, mode, nxt)], 1), prev[r], g)
    return nxt


@torch.no_grad()
def draw(net, ctx, prev, g):
    pres = torch.isfinite(prev); nxt = torch.full_like(prev, float("nan"))
    for k in range(6):
        if not pres[:, k].any():
            continue
        j = torch.full((len(prev),), k, device=prev.device, dtype=torch.long)
        b = torch.multinomial(torch.softmax(net(net_input(ctx, nxt, j)), -1), 1, generator=g)[:, 0]
        a = -np.pi + (b.float() + torch.rand(len(prev), generator=g, device=prev.device)) * (2 * np.pi / NB)
        nxt[:, k] = torch.where(pres[:, k], a, nxt[:, k])
    return nxt


def rollout_model(net, tid, D, table, steps, B, keep, seed, mode="none"):
    """Every residue advanced by the network. States are read off the generated angles with `table` (peptides, 24, NBINS)."""
    P = len(D["k"]); R = P * B; g = torch.Generator(device=DEV).manual_seed(seed); pep = np.repeat(np.arange(P), B)[:, None]; sl = np.arange(NS)[None]
    t = torch.from_numpy(np.repeat(tid, B, 0).reshape(-1).astype(np.int64)).to(DEV); pres = np.repeat(D["k"], B, 0) > 0
    a = np.repeat(D["ang"][:, 0], B, 0); s = np.repeat(D["st"][:, 0], B, 0).astype(np.int64)
    S = np.zeros((steps + 1, P, B, NS), np.int8); A = np.zeros((steps + 1, P, keep, NS), np.float32); S[0] = s.reshape(P, B, NS); A[0] = a.reshape(P, B, NS)[:, :keep]
    x = torch.from_numpy(a.reshape(R * 4, 6)).to(DEV)
    for i in range(1, steps + 1):
        x = sample(net, x, t, g, mode); a = x.cpu().numpy().reshape(R, NS)
        b = np.clip(((np.nan_to_num(a) + np.pi) / (2 * np.pi) * NBINS).astype(int), 0, NBINS - 1); s = np.where(pres, table[pep, sl, b], -1)
        S[i] = s.reshape(P, B, NS); A[i] = a.reshape(P, B, NS)[:, :keep]
    return S, A


def state_table(names, states, k):
    from exp20_rollout import THREE1
    T = np.zeros((len(names), NS, NBINS), np.int8)
    for p, name in enumerate(names):
        for s in range(NS):
            st = states.get((THREE1[name[s // 6]], TORS[s % 6]))
            if st is not None and len(st["bounds"]) >= 2 and k[p, s] >= 2:
                T[p, s] = np.searchsorted(np.array(st["bounds"]), np.arange(NBINS), side="right") % len(st["bounds"])
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dev", action="store_true"); ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--replicas", type=int, default=16); ap.add_argument("--keep", type=int, default=8); ap.add_argument("--calib", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--pep_states", type=int, default=20); ap.add_argument("--pep_lag_ps", type=float, default=200.0)
    ap.add_argument("--eval_split", default="4AA_test.csv"); ap.add_argument("--train_steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--neigh", default="none", choices=["none", "past", "chain"], help="Exp 27: what a residue sees of the residues next to it")
    ap.add_argument("--save", default=None, help="write the first two replicas of seed 0 as torsion files to this directory"); a = ap.parse_args()
    M = a.neigh; mtag = "" if M == "none" else f"_{M}"
    c = setup(a); De, K, B, run, out, tag, t0 = c.De, c.K, c.B, c.run, c.out, c.tag, c.t0
    run("context prior | pooled | seed 0", prior_layer(c.q, De["k"], B), None, "pooled", 0); names = ["same model", "context prior | pooled | seed 0"]
    tid_e = De["seq"] * 3 + c.pos_class[None]; table = state_table(De["names"], c.states, De["k"])
    # check: the table reproduces the stored states of the MD frames
    b = np.clip(((np.nan_to_num(De["ang"]) + np.pi) / (2 * np.pi) * NBINS).astype(int), 0, NBINS - 1); chk = table[np.arange(len(De["k"]))[:, None, None], np.arange(NS)[None, None], b]
    print(f"state table agrees with the stored MD states on {100 * (chk == De['st'])[(De['k'] > 0)[:, None, :].repeat(De['st'].shape[1], 1)].mean():.3f}% of frames", flush=True)
    # networks are always trained on the 360 training peptides that are not the rehearsal peptides, so one network serves every split
    Df = frames(c.fit, c.states, LAG); Dv = frames(c.val, c.states, LAG); Xf, Yf, Tf = pairs(Df, Df["seq"] * 3 + c.pos_class[None]); Xv, Yv, Tv = pairs(Dv, Dv["seq"] * 3 + c.pos_class[None])
    os.makedirs(f"{DATA}/exp25_nets{SUFFIX}", exist_ok=True); curves = {}
    for seed in range(a.seeds):
        path = f"{DATA}/exp25_nets{SUFFIX}/ar{mtag}_w{a.width}_s{a.train_steps}_seed{seed}.pt"; net = mlp(41 + EXTRA[M] + 18, NB, a.width).to(DEV)
        if os.path.exists(path):
            net.load_state_dict(torch.load(path, map_location=DEV)); net.eval()
        else:
            print(f"  training seed {seed} on {len(Xf)} pairs ({DEV})", flush=True); net, curves[seed] = train(Xf, Yf, Tf, Xv, Yv, Tv, seed, a.train_steps, a.batch, a.width, mode=M); torch.save(net.state_dict(), path)
        nm = f"no layer | trained generator{'' if M == 'none' else ', neighbours: ' + M} | seed {seed}"; S, A = rollout_model(net, tid_e, De, table, c.STEPS, B, a.keep, 3000 + seed, M)
        if a.save and seed == 0:
            from pep_common import load, SYMMETRIC
            for r in range(2):
                os.makedirs(f"{a.save}/rep{r}", exist_ok=True)
                for p, name in enumerate(De["names"]):
                    labs = load(name)[1]; cols = [(int(pp) - 1) * 6 + TORS.index(t) for pp, _, t in labs]; X = A[1:, p, r][:, cols].copy()
                    for j, (_, rr, t) in enumerate(labs):      # angles in memory are doubled for symmetric side chains, and `load` doubles what it reads: store the half
                        if (rr, t) in SYMMETRIC:
                            X[:, j] /= 2
                    np.savez(f"{a.save}/rep{r}/{name}.npz", ang=X, labels=np.array([f"{pp}:{rr}:{t}" for pp, rr, t in labs]), dt_ps=float(LAG), n_frames=c.STEPS)
        summarise(nm, read_out(S, A, De, K, B, c.pep_args), c.md, De, K, out, B); out[nm]["fallback"] = 0.0; names.append(nm); print(f"  {nm}: done at {time.time() - t0:.0f} s", flush=True)
    Ds = Df if a.dev else frames(c.src, c.states, LAG); fr = Analog(Ds, Ds["seq"] * 3 + c.pos_class[None], K, 10, False); nm = "no layer | free analog k=10"
    S, A = rollout_free(fr, tid_e, De, c.STEPS, B, a.keep, np.random.default_rng(1000)); summarise(nm, read_out(S, A, De, K, B, c.pep_args), c.md, De, K, out, B); out[nm]["fallback"] = 0.0; names.append(nm)
    out["curves"] = curves; os.makedirs(f"{HERE}/exp25_runs{SUFFIX}", exist_ok=True); json.dump(out, open(f"{HERE}/exp25_runs{SUFFIX}/{tag}{mtag}.json", "w"), indent=1)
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
    print(f"\nwrote exp25_runs{SUFFIX}/{tag}{mtag}.json in {time.time() - t0:.0f} s")
