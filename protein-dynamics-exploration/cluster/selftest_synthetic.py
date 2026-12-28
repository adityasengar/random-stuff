"""Self-test of kinetics_ratio.analyse on synthetic torsions with known kinetics. Needs no trajectory files.

Each "peptide" is a set of independent torsions. Every torsion hops between two wells at its own
rate and jitters inside the well; the slowest hop has relaxation time --t_slow_ps and the others
are spread between 50 ps and a third of that. "MD" is one trajectory; the "generated" trajectory is
an independent one with every rate multiplied by a speed factor, so the true ratio is 1 / speed.
Sizes follow the MDGen test: 100 ns of MD and 100 ns generated, frames every 10 ps, 44 features.

  python selftest_synthetic.py [--systems 20] [--t_slow_ps 2000] [--torsions 22]

Prints the median ratio over systems for speed 1, 2 and 0.5 with the states fitted on held-out MD
(--fit first, the default of kinetics_ratio.py) and on the scored MD itself (--fit all).
"""
import argparse
import numpy as np
from kinetics_ratio import analyse


def simulate(rs, t_ps, pop, centres, n, dt=10.0, jitter_ps=20.0, jitter_sd=0.3):
    """n frames of cos/sin features. t_ps: relaxation time per torsion; pop: population of the second well."""
    k = len(t_ps); lam = np.exp(-dt / t_ps); p01, p10 = (1 - lam) * pop, (1 - lam) * (1 - pop)
    rho = np.exp(-dt / jitter_ps); s = (rs.random(k) < pop); z = rs.standard_normal(k)
    ang = np.empty((n, k)); u = rs.random((n, k)); g = rs.standard_normal((n, k)) * np.sqrt(1 - rho ** 2)
    for i in range(n):
        s = np.where(s, u[i] >= p10, u[i] < p01); z = rho * z + g[i]
        ang[i] = np.where(s, centres[:, 1], centres[:, 0]) + jitter_sd * z
    return np.concatenate([np.cos(ang), np.sin(ang)], 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", type=int, default=20); ap.add_argument("--t_slow_ps", type=float, default=2000.0)
    ap.add_argument("--torsions", type=int, default=22); ap.add_argument("--frames", type=int, default=10000)
    q = ap.parse_args()
    base = dict(md_dt_ps=10.0, md_stride=1, gen_dt_ps=10.0, block_ps=10000.0, lag_ps=100.0, tica_lag_ps=100.0, states=100, bootstrap=20)
    res = {(fit, sp): [] for fit in ("first", "all") for sp in (1.0, 2.0, 0.5)}; extra = {"null": [], "insample": []}
    for i in range(q.systems):
        rs = np.random.default_rng(1000 + i)
        t = np.concatenate([[q.t_slow_ps], np.exp(rs.uniform(np.log(50), np.log(q.t_slow_ps / 3), q.torsions - 1))])
        pop = rs.uniform(0.2, 0.5, q.torsions); centres = np.stack([rs.uniform(-3, -1, q.torsions), rs.uniform(0.5, 2.5, q.torsions)], 1)
        md = simulate(rs, t, pop, centres, q.frames)
        for sp in (1.0, 2.0, 0.5):
            gen = simulate(rs, t / sp, pop, centres, q.frames, jitter_ps=20.0 / sp)
            for fit in ("first", "all"):
                r = analyse(md, gen, argparse.Namespace(fit=fit, **base), np.random.default_rng(0))
                res[(fit, sp)].append(r["ratio_t1"])
                if fit == "first" and sp == 1.0:
                    extra["null"].append(r["null_ratio_t1"]); extra["insample"].append(r["insample_ratio_t1"])

    def med(v):
        v = np.log(np.array(v)[np.isfinite(v)]); rs = np.random.default_rng(0); bs = [np.median(rs.choice(v, len(v))) for _ in range(2000)]
        return f"{np.exp(np.median(v)):.2f} ({np.exp(np.percentile(bs, 2.5)):.2f} to {np.exp(np.percentile(bs, 97.5)):.2f})"
    print(f"{q.systems} systems, slowest relaxation {q.t_slow_ps:.0f} ps, {2 * q.torsions} features, {q.frames * 10 / 1000:.0f} ns each. Median ratio (95% interval of the median):")
    for sp in (1.0, 2.0, 0.5):
        print(f"  true ratio {1 / sp:.1f}:  fit on held-out MD {med(res[('first', sp)])}   fit on the scored MD {med(res[('all', sp)])}")
    print(f"  MD against MD, two halves of the scored MD: {med(extra['null'])}   fitted half against scored half: {med(extra['insample'])}")
