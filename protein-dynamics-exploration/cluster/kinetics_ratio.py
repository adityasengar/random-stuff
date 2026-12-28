"""Does a generative MD emulator get relaxation times right? Per-system timescale ratio, emulator / MD.

For every system (for example a tetrapeptide) the script needs an MD trajectory and a generated
trajectory, each as NAME.xtc + NAME.pdb. Both are analysed through the same read-out:

  1. features: sin/cos of backbone and side-chain torsions (--features);
  2. TICA (lag --tica_lag_ps) and k-means states, fitted on one half of the MD trajectory (--fit);
  3. implied timescales of a Markov state model at lag --lag_ps, estimated the same way for the
     OTHER half of the MD trajectory and for the generated trajectory (reversible count matrix,
     counts only inside blocks);
  4. a model-free check: 1/e decay time of the autocorrelation of the first TICA coordinate.

Because both go through the same states, lag and estimator, read-out bias cancels in the ratio.
The states are fitted on MD frames that are not scored, so MD and the generated trajectory are both
out of sample. Fitting and scoring MD on the same frames (--fit all, the first version of this
script) reads MD slower than an independent trajectory with identical kinetics, which pushes the
ratio below 1 for a perfect emulator; selftest_synthetic.py measures that.

Noise is measured three ways: a block bootstrap per system; a null ratio between the two halves of
the scored MD (what "ratio" looks like when the kinetics are identical; each half is short, so its
spread overstates the noise of the main ratio); and insample_ratio_t1, the MD half the states were
fitted on against the scored half (above 1 shows the in-sample inflation, plus noise).

  python kinetics_ratio.py --md_dir data/4AA_sims --gen_dir out/mdgen --out results.csv
        [--md_layout nested]      MD files at md_dir/NAME/NAME.xtc (MDGen layout); "flat": md_dir/NAME.xtc
        [--md_dt_ps 0.1 --md_stride 100]   MD frame spacing and stride (default gives 10 ps)
        [--gen_dt_ps 10]          frame spacing of the generated trajectory
        [--block_ps 10000]        block length for counting and bootstrap (MDGen rollouts are 10 ns)
        [--fit first]             MD half used to fit TICA and states: first, second, or all (no hold-out)
        [--features sym]          sym: all torsions, with the symmetric side-chain ones (Phe/Tyr chi2,
                                  Asp chi2, Glu chi3) at doubled angle so a ring or carboxylate flip
                                  is not a transition; all: plain torsions; backbone: phi and psi only

Requires numpy, mdtraj, scikit-learn.
"""
import argparse
import csv
import os
import numpy as np

# Side-chain torsions whose value shifts by 180 degrees when two equivalent atoms swap labels.
SYMMETRIC = {("PHE", "chi2"), ("TYR", "chi2"), ("ASP", "chi2"), ("GLU", "chi3")}


def torsion_features(traj, mode="sym"):
    """cos and sin of each torsion, and one label per column."""
    import mdtraj as md
    funcs = [("phi", md.compute_phi), ("psi", md.compute_psi)]
    if mode != "backbone":
        funcs += [("chi1", md.compute_chi1), ("chi2", md.compute_chi2), ("chi3", md.compute_chi3), ("chi4", md.compute_chi4)]
    cols, labels = [], []
    for name, f in funcs:
        idx, ang = f(traj)
        for k in range(ang.shape[1]):
            res = traj.topology.atom(int(idx[k][1])).residue
            m = 2 if (mode == "sym" and (res.name, name) in SYMMETRIC) else 1
            tag = f"{res.name}{res.resSeq} {name}" + (" x2" if m == 2 else "")
            cols += [np.cos(m * ang[:, k]), np.sin(m * ang[:, k])]; labels += [tag + " cos", tag + " sin"]
    return np.stack(cols, 1).astype(np.float64), labels


def load(prefix, stride, mode="sym"):
    import mdtraj as md
    return torsion_features(md.load(prefix + ".xtc", top=prefix + ".pdb", stride=stride), mode)


def blocks(n, size):
    """Index ranges of consecutive blocks; a last partial block shorter than half a block is dropped."""
    out = [(s, min(s + size, n)) for s in range(0, n, size)]
    if len(out) > 1 and out[-1][1] - out[-1][0] < size // 2:
        out.pop()
    return out


class TICA:
    """Time-lagged independent component analysis with kinetic-map scaling, fitted on the given blocks only."""

    def fit(self, X, lag, bl, var_cut=0.95, max_dim=4):
        self.mean = np.concatenate([X[s:e] for s, e in bl]).mean(0); Xc = X - self.mean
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


def pieces(C, m, lag_ps, k=2):
    """Timescales from consecutive groups of m blocks, averaged over the groups (geometric mean)."""
    ts = np.array([timescales(sum(C[i:i + m]), lag_ps, k) for i in range(0, len(C) - m + 1, m)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return [float(np.exp(np.nanmean(np.log(ts[:, j])))) if np.isfinite(ts[:, j]).any() else np.nan for j in range(k)]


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


def analyse(md, gen, a, rs, labels=None):
    """md, gen: feature arrays. Returns a dict of timescales, ratios and noise estimates."""
    md_dt = a.md_dt_ps * a.md_stride
    bm, bg = blocks(len(md), int(round(a.block_ps / md_dt))), blocks(len(gen), int(round(a.block_ps / a.gen_dt_ps)))
    if a.fit == "all":
        fit_bl = eval_bl = bm
    else:
        if len(bm) < 4:
            raise ValueError("a held-out fit needs at least 4 MD blocks; use a shorter --block_ps or --fit all")
        h = len(bm) // 2
        fit_bl, eval_bl = (bm[:h], bm[h:]) if a.fit == "first" else (bm[h:], bm[:h])
    tica = TICA().fit(md, max(1, int(round(a.tica_lag_ps / md_dt))), fit_bl)
    ym, yg = tica.transform(md), tica.transform(gen)
    yfit = np.concatenate([ym[s:e] for s, e in fit_bl])
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=a.states, n_init=1, random_state=137).fit(yfit[::max(1, len(yfit) // 50000)])
    dm, dg = km.predict(ym), km.predict(yg)
    lm, lg = max(1, int(round(a.lag_ps / md_dt))), max(1, int(round(a.lag_ps / a.gen_dt_ps)))
    Cf, Cm, Cg = count_blocks(dm, fit_bl, lm, a.states), count_blocks(dm, eval_bl, lm, a.states), count_blocks(dg, bg, lg, a.states)
    # Equal lengths: a shorter trajectory reads slower through the same states (sparser counts), so the longer
    # side is cut into pieces as long as the shorter one and the timescales of the pieces are averaged.
    m = min(len(Cm), len(Cg))
    tm, tg = pieces(Cm, m, lm * md_dt), pieces(Cg, m, lg * a.gen_dt_ps)
    eval_ps = sum(e - s for s, e in eval_bl) * md_dt
    out = {"fit": a.fit, "md_eval_ns": eval_ps / 1000, "gen_ns": len(gen) * a.gen_dt_ps / 1000, "tica_dims": ym.shape[1],
           "t1_md_ps": tm[0], "t1_gen_ps": tg[0], "t2_md_ps": tm[1], "t2_gen_ps": tg[1],
           "ratio_t1": tg[0] / tm[0], "ratio_t2": tg[1] / tm[1]}
    # null: second half of the scored MD against its first half
    h = len(Cm) // 2                                                   # equal lengths; a middle block is left out
    if h >= 1:
        ta, tb = timescales(sum(Cm[:h]), lm * md_dt), timescales(sum(Cm[len(Cm) - h:]), lm * md_dt)
        out["null_ratio_t1"] = tb[0] / ta[0]
    else:
        out["null_ratio_t1"] = np.nan
    # in-sample inflation: the MD half the states were fitted on, against the scored half (equal lengths)
    mf = min(len(Cf), len(Cm))
    out["insample_ratio_t1"] = np.nan if a.fit == "all" else pieces(Cf, mf, lm * md_dt)[0] / pieces(Cm, mf, lm * md_dt)[0]
    # block bootstrap of log ratio
    lr = []
    for _ in range(a.bootstrap):
        im, ig = rs.integers(len(Cm), size=m), rs.integers(len(Cg), size=m)
        x, y = timescales(sum(Cm[i] for i in im), 1.0)[0], timescales(sum(Cg[i] for i in ig), 1.0)[0]
        if np.isfinite(x) and np.isfinite(y):
            lr.append(np.log(y * lg * a.gen_dt_ps) - np.log(x * lm * md_dt))
    out["ratio_t1_lo"], out["ratio_t1_hi"] = (np.exp(np.percentile(lr, [2.5, 97.5])) if len(lr) > 10 else (np.nan, np.nan))
    am = acf_time(ym[:, 0], eval_bl, md_dt, int(a.block_ps / md_dt / 2)); ag = acf_time(yg[:, 0], bg, a.gen_dt_ps, int(a.block_ps / a.gen_dt_ps / 2))
    out.update({"acf_md_ps": am, "acf_gen_ps": ag, "ratio_acf": ag / am})
    # resolved: slow MD timescale well above the lag and well below the block length and the scored MD length
    out["resolved"] = bool(np.isfinite(tm[0]) and tm[0] > 3 * a.lag_ps and tm[0] < min(a.block_ps, eval_ps / 10))
    # which torsion the slowest coordinate follows (to spot a side-chain flip standing in for the slow process)
    if labels is not None:
        xf = np.concatenate([md[s:e] for s, e in fit_bl]); c = np.abs([np.corrcoef(xf[:, j], yfit[:, 0])[0, 1] if xf[:, j].std() > 0 else 0.0 for j in range(xf.shape[1])])
        out["tic0_feature"], out["tic0_corr"] = labels[int(np.argmax(c))], float(np.max(c))
    return out


def summarise(rows):
    def line(key, sel):
        v = np.array([r[key] for r in sel if np.isfinite(r[key]) and r[key] > 0])
        if len(v) == 0:
            return f"  {key:17s} no values"
        lg = np.log(v); rs = np.random.default_rng(0)
        bs = [np.median(rs.choice(lg, len(lg))) for _ in range(2000)]
        return (f"  {key:17s} n={len(v):4d}  median {np.exp(np.median(lg)):.2f}  (95% interval {np.exp(np.percentile(bs, 2.5)):.2f} to {np.exp(np.percentile(bs, 97.5)):.2f})"
                f"  share below 1: {np.mean(v < 1):.2f}  spread (IQR) {np.exp(np.percentile(lg, 25)):.2f} to {np.exp(np.percentile(lg, 75)):.2f}")
    res = [r for r in rows if r["resolved"]]
    print(f"\n{len(rows)} systems, {len(res)} with a resolved slow MD timescale")
    for name, sel in (("resolved systems", res), ("all systems", rows)):
        print(name)
        for key in ("ratio_t1", "ratio_t2", "ratio_acf", "null_ratio_t1", "insample_ratio_t1"):
            print(line(key, sel))
    print("ratio = generated / MD; below 1 means the emulator relaxes too fast. null_ratio_t1 is MD against MD (two halves of the")
    print("scored MD). insample_ratio_t1 is the MD half the states were fitted on against the scored half; above 1 is in-sample inflation.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--md_dir", required=True); ap.add_argument("--gen_dir", required=True); ap.add_argument("--out", default="kinetics_ratio.csv")
    ap.add_argument("--names", nargs="*", default=[]); ap.add_argument("--md_layout", choices=("nested", "flat"), default="nested")
    ap.add_argument("--md_dt_ps", type=float, default=0.1); ap.add_argument("--md_stride", type=int, default=100)
    ap.add_argument("--gen_dt_ps", type=float, default=10.0); ap.add_argument("--block_ps", type=float, default=10000.0)
    ap.add_argument("--lag_ps", type=float, default=100.0); ap.add_argument("--tica_lag_ps", type=float, default=100.0)
    ap.add_argument("--states", type=int, default=100); ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--fit", choices=("first", "second", "all"), default="first"); ap.add_argument("--features", choices=("sym", "all", "backbone"), default="sym")
    a = ap.parse_args()
    names = a.names or sorted(f[:-4] for f in os.listdir(a.gen_dir) if f.endswith(".xtc"))
    rows, rs = [], np.random.default_rng(0)
    for name in names:
        mdp = f"{a.md_dir}/{name}/{name}" if a.md_layout == "nested" else f"{a.md_dir}/{name}"
        if not (os.path.exists(mdp + ".xtc") and os.path.exists(f"{a.gen_dir}/{name}.xtc")):
            print("skip", name); continue
        try:
            (xm, labels), (xg, labels_g) = load(mdp, a.md_stride, a.features), load(f"{a.gen_dir}/{name}", 1, a.features)
            if xm.shape[1] != xg.shape[1]:
                raise ValueError(f"MD and generated topologies give different torsions ({xm.shape[1]} against {xg.shape[1]} columns)")
            r = analyse(xm, xg, a, rs, labels)
        except Exception as e:
            print("error", name, e); continue
        r = {"name": name, "features": a.features, **r}; rows.append(r)
        print(f"{name}: t1 MD {r['t1_md_ps']:.0f} ps, generated {r['t1_gen_ps']:.0f} ps, ratio {r['ratio_t1']:.2f} "
              f"({r['ratio_t1_lo']:.2f} to {r['ratio_t1_hi']:.2f}), MD-vs-MD {r['null_ratio_t1']:.2f}, in-sample {r['insample_ratio_t1']:.2f}, "
              f"ACF ratio {r['ratio_acf']:.2f}, slowest coordinate follows {r['tic0_feature']} ({r['tic0_corr']:.2f})", flush=True)
    if rows:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        summarise(rows)
