"""Does a generative MD emulator get relaxation times right? Per-system timescale ratio, emulator / MD.

For every system (for example a tetrapeptide) the script needs an MD trajectory and a generated
trajectory, each as NAME.xtc + NAME.pdb. Both are analysed through the same read-out:

  1. features: sin/cos of backbone and side-chain torsions;
  2. TICA fitted on the MD trajectory only (lag --tica_lag_ps), k-means states fitted on MD only;
  3. implied timescales of a Markov state model at lag --lag_ps, estimated the same way for MD and
     for the generated trajectory (reversible count matrix, counts only inside blocks);
  4. a model-free check: 1/e decay time of the autocorrelation of the first MD TICA coordinate.

Because both go through the same states, lag and estimator, read-out bias cancels in the ratio.
Noise is measured two ways: a block bootstrap per system, and a null ratio between the two halves of
the MD trajectory (what "ratio" looks like when the kinetics are identical).

  python kinetics_ratio.py --md_dir data/4AA_sims --gen_dir out/mdgen --out results.csv
        [--md_layout nested]      MD files at md_dir/NAME/NAME.xtc (MDGen layout); "flat": md_dir/NAME.xtc
        [--md_dt_ps 0.1 --md_stride 100]   MD frame spacing and stride (default gives 10 ps)
        [--gen_dt_ps 10]          frame spacing of the generated trajectory
        [--block_ps 10000]        block length for counting and bootstrap (MDGen rollouts are 10 ns)

Requires numpy, mdtraj, scikit-learn.
"""
import argparse
import csv
import os
import numpy as np


def torsion_features(traj):
    import mdtraj as md
    ang = [f(traj)[1] for f in (md.compute_phi, md.compute_psi, md.compute_chi1, md.compute_chi2, md.compute_chi3, md.compute_chi4)]
    ang = np.concatenate([a for a in ang if a.shape[1] > 0], 1)
    return np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float64)


def load(prefix, stride):
    import mdtraj as md
    return torsion_features(md.load(prefix + ".xtc", top=prefix + ".pdb", stride=stride))


def blocks(n, size):
    """Index ranges of consecutive blocks; a last partial block shorter than half a block is dropped."""
    out = [(s, min(s + size, n)) for s in range(0, n, size)]
    if len(out) > 1 and out[-1][1] - out[-1][0] < size // 2:
        out.pop()
    return out


class TICA:
    """Time-lagged independent component analysis with kinetic-map scaling."""

    def fit(self, X, lag, bl, var_cut=0.95, max_dim=4):
        self.mean = X.mean(0); Xc = X - self.mean
        a = np.concatenate([Xc[s:e - lag] for s, e in bl if e - s > lag]); b = np.concatenate([Xc[s + lag:e] for s, e in bl if e - s > lag])
        C0 = (a.T @ a + b.T @ b) / (2 * len(a)); Ct = (a.T @ b + b.T @ a) / (2 * len(a))
        w, V = np.linalg.eigh(C0); keep = w > 1e-8 * w.max(); Wh = V[:, keep] / np.sqrt(w[keep])
        lam, U = np.linalg.eigh(Wh.T @ Ct @ Wh); order = np.argsort(lam)[::-1]; lam, U = lam[order], U[:, order]
        pos = lam > 0; lam, U = lam[pos], U[:, pos]
        d = int(min(max_dim, 1 + np.searchsorted(np.cumsum(lam ** 2) / np.sum(lam ** 2), var_cut)))
        self.W = (Wh @ U[:, :d]) * lam[:d]; self.eig = lam[:d]
        return self

    def transform(self, X):
        return (X - self.mean) @ self.W


def count_blocks(d, bl, lag, n):
    """One count matrix per block (no transition crosses a block boundary)."""
    return [np.bincount(d[s:e - lag] * n + d[s + lag:e], minlength=n * n).reshape(n, n).astype(float) for s, e in bl if e - s > lag]


def timescales(C, lag_ps, k=2):
    """Implied timescales (ps) of the reversible model on the largest connected set of visited states."""
    S = C + C.T
    n = len(S); seen = np.zeros(n, bool); best = []
    for i in np.flatnonzero(S.sum(1) > 0):
        if not seen[i]:
            comp = [i]; seen[i] = True; q = [i]
            while q:
                for j in np.flatnonzero(S[q.pop()] > 0):
                    if not seen[j]:
                        seen[j] = True; comp.append(j); q.append(j)
            if S[comp].sum() > (S[best].sum() if best else 0):
                best = comp
    S = S[np.ix_(best, best)]
    if len(S) < 3:
        return [np.nan] * k
    p = S.sum(1); M = S / np.sqrt(np.outer(p, p))                      # symmetric form, real eigenvalues
    w = np.sort(np.linalg.eigvalsh(M))[::-1][1:k + 1]
    return [(-lag_ps / np.log(x)) if 0 < x < 1 else np.nan for x in w]


def acf_time(x, bl, dt_ps, max_frames):
    """Time at which the block-wise autocorrelation of x first drops below 1/e."""
    x = x - np.concatenate([x[s:e] for s, e in bl]).mean(); v = np.mean(np.concatenate([x[s:e] for s, e in bl]) ** 2)
    prev = 1.0
    for l in range(1, max_frames):
        seg = [(x[s:e - l] * x[s + l:e]).sum() for s, e in bl if e - s > l]; cnt = sum(e - s - l for s, e in bl if e - s > l)
        if cnt == 0:
            break
        c = sum(seg) / cnt / v
        if c < np.exp(-1):
            return dt_ps * (l - 1 + (prev - np.exp(-1)) / max(prev - c, 1e-12))
        prev = c
    return np.nan


def analyse(md, gen, a, rs):
    """md, gen: feature arrays. Returns a dict of timescales, ratios and noise estimates."""
    md_dt = a.md_dt_ps * a.md_stride
    bm, bg = blocks(len(md), int(round(a.block_ps / md_dt))), blocks(len(gen), int(round(a.block_ps / a.gen_dt_ps)))
    tica = TICA().fit(md, max(1, int(round(a.tica_lag_ps / md_dt))), bm)
    ym, yg = tica.transform(md), tica.transform(gen)
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=a.states, n_init=1, random_state=137).fit(ym[::max(1, len(ym) // 50000)])
    dm, dg = km.predict(ym), km.predict(yg)
    lm, lg = max(1, int(round(a.lag_ps / md_dt))), max(1, int(round(a.lag_ps / a.gen_dt_ps)))
    Cm, Cg = count_blocks(dm, bm, lm, a.states), count_blocks(dg, bg, lg, a.states)
    tm, tg = timescales(sum(Cm), lm * md_dt), timescales(sum(Cg), lg * a.gen_dt_ps)
    out = {"md_ns": len(md) * md_dt / 1000, "gen_ns": len(gen) * a.gen_dt_ps / 1000, "tica_dims": ym.shape[1],
           "t1_md_ps": tm[0], "t1_gen_ps": tg[0], "t2_md_ps": tm[1], "t2_gen_ps": tg[1],
           "ratio_t1": tg[0] / tm[0], "ratio_t2": tg[1] / tm[1]}
    # null: second half of MD against first half
    h = len(Cm) // 2
    if h >= 1:
        ta, tb = timescales(sum(Cm[:h]), lm * md_dt), timescales(sum(Cm[h:]), lm * md_dt)
        out["null_ratio_t1"] = tb[0] / ta[0]
    else:
        out["null_ratio_t1"] = np.nan
    # block bootstrap of log ratio
    lr = []
    for _ in range(a.bootstrap):
        im, ig = rs.integers(len(Cm), size=len(Cm)), rs.integers(len(Cg), size=len(Cg))
        x, y = timescales(sum(Cm[i] for i in im), 1.0)[0], timescales(sum(Cg[i] for i in ig), 1.0)[0]
        if np.isfinite(x) and np.isfinite(y):
            lr.append(np.log(y * lg * a.gen_dt_ps) - np.log(x * lm * md_dt))
    out["ratio_t1_lo"], out["ratio_t1_hi"] = (np.exp(np.percentile(lr, [2.5, 97.5])) if len(lr) > 10 else (np.nan, np.nan))
    am = acf_time(ym[:, 0], bm, md_dt, int(a.block_ps / md_dt / 2)); ag = acf_time(yg[:, 0], bg, a.gen_dt_ps, int(a.block_ps / a.gen_dt_ps / 2))
    out.update({"acf_md_ps": am, "acf_gen_ps": ag, "ratio_acf": ag / am})
    # resolved: slow MD timescale well above the lag and well below the block and trajectory lengths
    out["resolved"] = bool(np.isfinite(tm[0]) and tm[0] > 3 * a.lag_ps and tm[0] < min(a.block_ps, len(md) * md_dt / 10))
    return out


def summarise(rows):
    def line(key, sel):
        v = np.array([r[key] for r in sel if np.isfinite(r[key]) and r[key] > 0])
        if len(v) == 0:
            return f"  {key:15s} no values"
        lg = np.log(v); rs = np.random.default_rng(0)
        bs = [np.median(rs.choice(lg, len(lg))) for _ in range(2000)]
        return (f"  {key:15s} n={len(v):4d}  median {np.exp(np.median(lg)):.2f}  (95% interval {np.exp(np.percentile(bs, 2.5)):.2f} to {np.exp(np.percentile(bs, 97.5)):.2f})"
                f"  share below 1: {np.mean(v < 1):.2f}  spread (IQR) {np.exp(np.percentile(lg, 25)):.2f} to {np.exp(np.percentile(lg, 75)):.2f}")
    res = [r for r in rows if r["resolved"]]
    print(f"\n{len(rows)} systems, {len(res)} with a resolved slow MD timescale")
    for name, sel in (("resolved systems", res), ("all systems", rows)):
        print(name)
        for key in ("ratio_t1", "ratio_t2", "ratio_acf", "null_ratio_t1"):
            print(line(key, sel))
    print("ratio = generated / MD; below 1 means the emulator relaxes too fast. null_ratio_t1 is MD against MD.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--md_dir", required=True); ap.add_argument("--gen_dir", required=True); ap.add_argument("--out", default="kinetics_ratio.csv")
    ap.add_argument("--names", nargs="*", default=[]); ap.add_argument("--md_layout", choices=("nested", "flat"), default="nested")
    ap.add_argument("--md_dt_ps", type=float, default=0.1); ap.add_argument("--md_stride", type=int, default=100)
    ap.add_argument("--gen_dt_ps", type=float, default=10.0); ap.add_argument("--block_ps", type=float, default=10000.0)
    ap.add_argument("--lag_ps", type=float, default=100.0); ap.add_argument("--tica_lag_ps", type=float, default=100.0)
    ap.add_argument("--states", type=int, default=100); ap.add_argument("--bootstrap", type=int, default=200)
    a = ap.parse_args()
    names = a.names or sorted(f[:-4] for f in os.listdir(a.gen_dir) if f.endswith(".xtc"))
    rows, rs = [], np.random.default_rng(0)
    for name in names:
        mdp = f"{a.md_dir}/{name}/{name}" if a.md_layout == "nested" else f"{a.md_dir}/{name}"
        if not (os.path.exists(mdp + ".xtc") and os.path.exists(f"{a.gen_dir}/{name}.xtc")):
            print("skip", name); continue
        try:
            r = analyse(load(mdp, a.md_stride), load(f"{a.gen_dir}/{name}", 1), a, rs)
        except Exception as e:
            print("error", name, e); continue
        r = {"name": name, **r}; rows.append(r)
        print(f"{name}: t1 MD {r['t1_md_ps']:.0f} ps, generated {r['t1_gen_ps']:.0f} ps, ratio {r['ratio_t1']:.2f} "
              f"({r['ratio_t1_lo']:.2f} to {r['ratio_t1_hi']:.2f}), MD-vs-MD {r['null_ratio_t1']:.2f}, ACF ratio {r['ratio_acf']:.2f}", flush=True)
    if rows:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        summarise(rows)
