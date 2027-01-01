"""Exp 26: what the time-scale read-outs do not look at: torsion distributions and coupling between residues.

The analog generator and the trained generator of Exp 25 draw every residue on its own, so they cannot
reproduce any dependence between residues. This measures how much there is in MD and what each source has.

Everything is read every 50 ps and in 50 ns pieces (1,000 frames), so every comparison is between equal lengths.

  distributions  Jensen-Shannon divergence (nats, 36 bins) between the histogram of a torsion in a generated
                 50 ns piece and in the other 50 ns half of the MD. Floor: the two MD halves against each other.
  coupling       mutual information (nats, 6 bins of 60 degrees per torsion) between two torsions of different
                 residues, minus its mean over circular time shifts of one of them (the value two independent
                 series of the same length and memory give). Mean over the two 50 ns pieces.

  python exp26_coupling.py --gen MDGen=DIR:10 analog=DIR:50 --out exp26_runs/test.json
"""
import os, sys, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pep_common import HERE, DATA, split, load_states
from exp20_rollout import frames, TORS, NS, LAG

PIECE, NBJ, NBM, SHIFTS = 1000, 36, 6, 8


def angles(names, states, d, dt):
    """Angles every 50 ps (peptides, 2,000 frames, 24 slots). Symmetric side chains come doubled from the loader."""
    s = LAG / dt; assert s == int(s)
    return frames(names, states, int(s), d, 2 * PIECE)["ang"].astype(np.float64)


def bins(x, nb):
    return np.clip(((np.nan_to_num(x) + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1)


def jsd(a, b):
    p = np.bincount(a, minlength=NBJ) / len(a); q = np.bincount(b, minlength=NBJ) / len(b); m = (p + q) / 2
    f = lambda u: np.sum(u[u > 0] * np.log(u[u > 0] / m[u > 0]))
    return 0.5 * f(p) + 0.5 * f(q)


def mi(a, b):
    j = np.bincount(a * NBM + b, minlength=NBM * NBM).reshape(NBM, NBM) / len(a); pa, pb = j.sum(1, keepdims=True), j.sum(0, keepdims=True); ok = j > 0
    return float(np.sum(j[ok] * np.log(j[ok] / (pa @ pb)[ok])))


def coupling(B, pairs, rs):
    """Mutual information minus its time-shifted value, for every pair of slots, mean over the 50 ns pieces. B: (frames, slots) bins."""
    out = np.zeros(len(pairs))
    for i, (s, t) in enumerate(pairs):
        v = []
        for p in range(2):
            a, b = B[p * PIECE:(p + 1) * PIECE, s], B[p * PIECE:(p + 1) * PIECE, t]
            v.append(mi(a, b) - np.mean([mi(a, np.roll(b, k)) for k in rs.integers(PIECE // 4, 3 * PIECE // 4, SHIFTS)]))
        out[i] = np.mean(v)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ref", default=DATA); ap.add_argument("--gen", nargs="+", required=True, help="name=directory:frame spacing in ps")
    ap.add_argument("--states", default=f"{HERE}/states_train400.json"); ap.add_argument("--split", default="4AA_test.csv"); ap.add_argument("--out", default=None); a = ap.parse_args()
    gens = {g.split("=")[0]: (g.split("=")[1].rsplit(":", 1)[0], float(g.rsplit(":", 1)[1])) for g in a.gen}; states = load_states(a.states)
    names = [n for n in split(a.split) if os.path.exists(f"{a.ref}/{n}.npz") and all(os.path.exists(f"{d}/{n}.npz") for d, _ in gens.values())]
    A = {"MD": angles(names, states, a.ref, 1.0)}; A.update({g: angles(names, states, d, dt) for g, (d, dt) in gens.items()})
    rs = np.random.default_rng(0); present = np.isfinite(A["MD"][:, 0]); tor = np.array([TORS[s % 6] for s in range(NS)]); res = {"names": names}
    print(f"{len(names)} peptides, 2 x 50 ns each, read every {LAG} ps\n")
    # distributions
    J = {g: np.full((len(names), NS), np.nan) for g in ["MD halves"] + list(gens)}
    for n in range(len(names)):
        for s in np.flatnonzero(present[n]):
            m = bins(A["MD"][n, :, s], NBJ); J["MD halves"][n, s] = jsd(m[:PIECE], m[PIECE:])
            for g in gens:
                x = bins(A[g][n, :, s], NBJ); J[g][n, s] = 0.5 * (jsd(x[:PIECE], m[PIECE:]) + jsd(x[PIECE:], m[:PIECE]))
    print("Jensen-Shannon divergence of a torsion's histogram, 50 ns generated against 50 ns of MD; median over torsions (share of torsions above twice the MD value)")
    print(f"  {'torsion':8s}{'n':>6s}" + "".join(f"{g:>26s}" for g in J))
    for t in TORS + ["all"]:
        u = present & ((tor == t)[None] if t != "all" else True)
        if u.any():
            print(f"  {t:8s}{u.sum():6d}" + "".join(f"{np.median(J[g][u]):17.4f} ({np.mean(J[g][u] > 2 * J['MD halves'][u]):5.2f}) " for g in J))
            res.setdefault("jsd", {})[t] = {g: {"median": float(np.median(J[g][u])), "mean": float(np.mean(J[g][u])), "above_twice_md": float(np.mean(J[g][u] > 2 * J["MD halves"][u]))} for g in J}
    # coupling between residues
    rows = []; per = {g: [] for g in ["MD", "MD first half", "MD second half"] + list(gens)}
    for n in range(len(names)):
        sl = np.flatnonzero(present[n]); pairs = [(s, t) for i, s in enumerate(sl) for t in sl[i + 1:] if s // 6 != t // 6]
        Bm = bins(A["MD"][n], NBM); c = {"MD": coupling(Bm, pairs, rs)}
        h = []
        for p in range(2):                                 # the two MD halves, each read like a single 50 ns piece
            v = np.zeros(len(pairs))
            for i, (s, t) in enumerate(pairs):
                x, y = Bm[p * PIECE:(p + 1) * PIECE, s], Bm[p * PIECE:(p + 1) * PIECE, t]
                v[i] = mi(x, y) - np.mean([mi(x, np.roll(y, k)) for k in rs.integers(PIECE // 4, 3 * PIECE // 4, SHIFTS)])
            h.append(v)
        c["MD first half"], c["MD second half"] = h
        for g in gens:
            c[g] = coupling(bins(A[g][n], NBM), pairs, rs)
        for i, (s, t) in enumerate(pairs):
            rows.append((n, s, t, abs(s // 6 - t // 6)) + tuple(c[g][i] for g in per))
        for g in per:
            per[g].append(float(c[g].sum()))
    R = np.array(rows); cols = list(per); sep = R[:, 3]
    print(f"\ncoupling between torsions of different residues: {len(R)} pairs in {len(names)} peptides; mutual information above the time-shifted value, nats")
    print(f"  {'source':18s}{'mean per pair':>15s}{'adjacent res.':>15s}{'further apart':>15s}{'sum per peptide, median':>26s}{'share of MD sum':>17s}{'correlation with MD over pairs':>33s}")
    md = R[:, 4]; tot = np.array(per["MD"]); res["coupling"] = {}
    for i, g in enumerate(cols):
        x = R[:, 4 + i]; other = R[:, 4 + cols.index("MD second half")] if g == "MD first half" else md
        share = np.sum(per[g]) / np.sum(tot); corr = np.corrcoef(x, other)[0, 1] if g not in ("MD", "MD second half") else float("nan")
        print(f"  {g:18s}{x.mean():15.4f}{x[sep == 1].mean():15.4f}{x[sep > 1].mean():15.4f}{np.median(per[g]):26.3f}{share:17.2f}{corr:33.2f}")
        res["coupling"][g] = {"mean_pair": float(x.mean()), "adjacent": float(x[sep == 1].mean()), "apart": float(x[sep > 1].mean()), "median_sum": float(np.median(per[g])), "share": float(share), "corr": float(corr), "per_peptide": per[g]}
    print("  (the row 'MD first half' is correlated with the second half: what one 50 ns piece of a correct model gives against another)")
    # the most coupled pairs are picked on the first MD half and read on everything else, so the MD value is not inflated by the selection
    h1, h2 = R[:, 4 + cols.index("MD first half")], R[:, 4 + cols.index("MD second half")]; top = np.argsort(-h1)[:len(h1) // 20]
    gen2 = {}
    for g in gens:                                          # second 50 ns piece of each generated trajectory, read like the second MD half
        v = []
        for n, s_, t_ in R[top, :3].astype(int):
            x, y = bins(A[g][n, PIECE:, s_], NBM), bins(A[g][n, PIECE:, t_], NBM); v.append(mi(x, y) - np.mean([mi(x, np.roll(y, k)) for k in rs.integers(PIECE // 4, 3 * PIECE // 4, SHIFTS)]))
        gen2[g] = np.array(v)
    bt = lambda v: np.percentile([np.mean(rs.choice(v, len(v))) for _ in range(2000)], [2.5, 97.5])
    print(f"\nthe 5% of pairs with the most coupling in the first MD half ({len(top)} pairs, mean there {h1[top].mean():.3f} nats), read on a second 50 ns (mean, 95% interval over pairs):")
    print("  " + "; ".join(f"{g} {v.mean():.3f} ({bt(v)[0]:.3f} to {bt(v)[1]:.3f})" for g, v in [("MD second half", h2[top])] + list(gen2.items())))
    kinds = {}
    for r in R[top]:
        k = "-".join(sorted((TORS[int(r[1]) % 6], TORS[int(r[2]) % 6]))) + (" adjacent" if r[3] == 1 else " apart"); kinds[k] = kinds.get(k, 0) + 1
    print("  which pairs these are: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])[:8]))
    # totals with an interval over peptides
    P = {g: np.array(per[g]) for g in per}
    for g in ["MD first half"] + list(gens):
        ref = P["MD second half"] if g == "MD first half" else P["MD"]; b = [(lambda ix: P[g][ix].sum() / ref[ix].sum())(rs.integers(0, len(ref), len(ref))) for _ in range(2000)]
        print(f"  share of the MD coupling, summed over all pairs: {g} {P[g].sum() / ref.sum():.2f} ({np.percentile(b, 2.5):.2f} to {np.percentile(b, 97.5):.2f}, bootstrap over peptides)")
        res["coupling"][g]["share_interval"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    res["coupling"]["top5pct"] = {"MD first half (selected on)": float(h1[top].mean()), "MD second half": float(h2[top].mean()), **{g: float(v.mean()) for g, v in gen2.items()}}
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1); print(f"\nwrote {a.out}")
